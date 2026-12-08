"""Fine-tune a scientific encoder to predict the complete five-grade distribution."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
from torch import nn
from torch.utils.data import ConcatDataset, Subset
import transformers.utils.import_utils as optional

optional._torchvision_available = False
optional._librosa_available = False
from adapters import AutoAdapterModel
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

import train_aligned_oof_specter as aligned

ADAPTER = "allenai/specter2_classification"
ADAPTER_REVISION = "d843816b414a856d9a5268d5865f188bb589e6e1"
SCIBERT = "allenai/scibert_scivocab_uncased"
SCIBERT_REVISION = "24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1"
EPOCHS = 3
EFFECTIVE_BATCH = 16
UPPER_LAYERS = 4
CONTRIBUTION = re.compile(r"\b(?:we (?:present|propose|introduce|prove|show|develop)|our (?:method|results|approach)|this (?:paper|work))\b", re.I)


class GradeModel(nn.Module):
    def __init__(self, use_adapter, *, scibert=False, full_encoder=False):
        super().__init__()
        if use_adapter:
            self.encoder = AutoAdapterModel.from_pretrained(aligned.MODEL_NAME, revision=aligned.MODEL_REVISION,
                                                           local_files_only=True)
            path = Path(hf_hub_download(ADAPTER, "adapter_config.json", revision=ADAPTER_REVISION,
                                        local_files_only=True)).parent
            name = self.encoder.load_adapter(str(path), load_as="grades", set_active=True)
            self.encoder.train_adapter(name)
            layers = self.encoder.bert.encoder.layer
        else:
            name, revision = (SCIBERT, SCIBERT_REVISION) if scibert else (aligned.MODEL_NAME, aligned.MODEL_REVISION)
            self.encoder = AutoModel.from_pretrained(name, revision=revision, local_files_only=True)
            if not scibert and not full_encoder:
                self.encoder.requires_grad_(False)
            layers = self.encoder.encoder.layer
        for layer in layers[-UPPER_LAYERS:]:
            layer.requires_grad_(True)
        self.head = nn.Sequential(nn.Dropout(.1), nn.Linear(self.encoder.config.hidden_size, 5))

    def forward(self, **inputs):
        hidden = self.encoder(**inputs).last_hidden_state[:, 0]
        return self.head(hidden)


def grade_loss(logits, gain):
    logits = logits.float()
    label = (gain * 4).round().long()
    prob = logits.softmax(dim=1)
    cumulative = 1 - prob.cumsum(dim=1)[:, :-1]
    ordinal = (label[:, None] > torch.arange(4, device=logits.device)).float()
    ordinal_loss = nn.functional.binary_cross_entropy(cumulative.clamp(1e-6, 1-1e-6), ordinal)
    return nn.functional.cross_entropy(logits, label) + .35 * ordinal_loss


def grade_probabilities(logits, objective):
    logits = logits.float()
    if objective != "coverage_hurdle":
        return logits.softmax(dim=1)
    worthwhile = logits[:, :1].sigmoid()
    return torch.cat((1 - worthwhile, worthwhile * logits[:, 1:].softmax(dim=1)), dim=1)


def probability_loss(logits, gain, objective):
    logits = logits.float()
    label = (gain * 4).round().long()
    probabilities = grade_probabilities(logits, objective)
    expected_gain = probabilities @ torch.linspace(0, 1, 5, device=logits.device)
    gain_error = nn.functional.mse_loss(expected_gain, gain)
    if objective == "ranked_probability":
        threshold = label[:, None].gt(torch.arange(4, device=logits.device))
        cumulative = 1 - probabilities.cumsum(dim=1)[:, :-1]
        weights = torch.tensor([2., 1., 1., 1.], device=logits.device)
        ranked_error = ((cumulative - threshold.float()).square() * weights).sum(1).mean() / weights.sum()
        return .45 * nn.functional.cross_entropy(logits, label) + 2.5 * ranked_error + .5 * gain_error

    positive = label > 0
    coverage_loss = nn.functional.binary_cross_entropy_with_logits(logits[:, 0], positive.float())
    conditional = logits[:, 1:].softmax(dim=1)
    target = (label - 1).clamp_min(0)
    threshold = target[:, None].gt(torch.arange(3, device=logits.device))
    cumulative = 1 - conditional.cumsum(dim=1)[:, :-1]
    ranked_error = (cumulative - threshold.float()).square().mean(1)
    exact_loss = nn.functional.cross_entropy(logits[:, 1:], target, reduction="none")
    conditional_loss = ((2.5 * ranked_error + .45 * exact_loss) * positive).sum() / positive.sum().clamp_min(1)
    return coverage_loss + .65 * conditional_loss + .5 * gain_error


def hard_neighbors(papers):
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=1, dtype=np.float32).fit_transform(papers.title)
    similarity = (words @ words.T).toarray()
    grade = papers.Label.to_numpy()
    venue = papers.venue.to_numpy()
    titles = aligned.normalize_title(papers.title).to_numpy()
    opposing = ((grade[:, None] == 1) & (grade[None, :] >= 3)) | ((grade[:, None] >= 3) & (grade[None, :] == 1))
    valid = opposing & (venue[:, None] == venue[None, :]) & (titles[:, None] != titles[None, :]) & (similarity >= .12)
    np.fill_diagonal(valid, False)
    similarity[~valid] = -1.
    k = min(20, len(papers))
    top = np.argpartition(similarity, -k, axis=1)[:, -k:]
    neighbors = []
    for row, candidates in enumerate(top):
        candidates = candidates[similarity[row, candidates] >= 0]
        order = np.argsort(-similarity[row, candidates], kind="stable")
        neighbors.append(candidates[order])
    return neighbors


def epoch_pairs(rows, neighbors, rng):
    randomized = rng.permutation(len(rows))
    available = np.ones(len(rows), dtype=bool)
    pairs = []
    for first in randomized:
        if not available[first]:
            continue
        valid = neighbors[first][available[neighbors[first]]]
        if len(valid):
            other = int(valid[0])
            available[[first, other]] = False
            pairs.append((first, other, True))
    leftover = randomized[available[randomized]]
    pairs.extend((first, second, False) for first, second in zip(leftover[::2], leftover[1::2]))
    order, marks = [], []
    for index in rng.permutation(len(pairs)):
        first, second, hard = pairs[index]
        order.extend((first, second))
        marks.append(hard)
    if len(leftover) % 2:
        order.append(leftover[-1])
    return rows[np.asarray(order, dtype=int)], np.asarray(marks, dtype=bool)


def hard_pair_loss(logits, gain, flags):
    n_pairs = len(flags)
    if not n_pairs:
        return logits.sum() * 0
    probabilities = logits[:2*n_pairs].float().softmax(dim=1)
    expected = probabilities @ torch.linspace(0, 1, 5, device=logits.device)
    gap = (expected[0::2] - expected[1::2]) * (gain[:2*n_pairs:2] - gain[1:2*n_pairs:2]).sign()
    active = torch.as_tensor(flags, device=logits.device, dtype=torch.float32)
    return (nn.functional.softplus(-gap / .25) * active).sum() / active.sum().clamp_min(1.)


def listwise_loss(logits, gain):
    distribution = logits.float().softmax(dim=1)
    expected_gain = distribution @ torch.linspace(0, 1, 5, device=logits.device)
    predicted = expected_gain + .35 * (1 - distribution[:, 0])
    target = gain + .35 * gain.gt(0).float()
    return -(target.div(.25).softmax(dim=0) * predicted.div(.25).log_softmax(dim=0)).sum()


def venue_batches(rows, venues, batch_size, rng):
    batches, remainder = [], []
    for venue in np.unique(venues):
        block = rng.permutation(rows[venues == venue])
        end = len(block) // batch_size * batch_size
        batches.extend(block[:end].reshape(-1, batch_size))
        remainder.extend(block[end:])
    tail = rng.permutation(np.asarray(remainder, dtype=int))
    end = len(tail) // batch_size * batch_size
    batches.extend(tail[:end].reshape(-1, batch_size))
    shuffled = [batches[i] for i in rng.permutation(len(batches))]
    return np.concatenate((*shuffled, tail[end:]))


def abstract_sentence(title, abstract):
    terms = set(re.findall(r"\b[a-z]{4,}\b", title.lower()))
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", abstract.strip())

    def sentence_score(sentence):
        words = set(re.findall(r"\b[a-z]{4,}\b", sentence.lower()))
        return len(words & terms) / math.sqrt(max(1, len(words))) + .3 * bool(CONTRIBUTION.search(sentence))

    best = max(sentences, key=sentence_score)
    return " ".join(best.split()[:48])


def with_abstract_views(papers, project, tokenizer, texts, targets, dataset):
    matches = pd.read_csv(project / "data/abstract_matches.csv", dtype={"id": str}, keep_default_na=False).set_index("id")
    matches = matches.loc[papers.id]
    valid = (matches.status.eq("matched") & pd.to_numeric(matches.title_similarity, errors="coerce").ge(.95)
             & matches.abstract.str.len().ge(100)).to_numpy()
    separator = tokenizer.sep_token or "[SEP]"
    views = []
    for index, row in enumerate(papers.itertuples(index=False)):
        if not valid[index]:
            views.append(texts[index])
            continue
        sentence = abstract_sentence(row.title, matches.abstract.iloc[index])
        views.append(f"Title: {row.title} {separator} Venue: {row.venue}; Year: {row.year} "
                     f"{separator} Abstract: {sentence} {separator} Authors: {row.authors}")
    augmented = aligned.PaperDataset(tokenizer, views, targets, aligned.MAX_LENGTH_TITLE)
    print(f"Verified compact abstracts: {int(valid.sum())}/{len(papers)}", flush=True)
    return ConcatDataset((dataset, augmented)), valid


def iterate(model, loader, device, objective=None):
    model.eval()
    values = []
    with torch.inference_mode():
        for batch in loader:
            batch.pop("targets")
            inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**inputs)
            values.append(grade_probabilities(logits, objective).cpu().numpy())
    scores = np.concatenate(values)
    if not np.isfinite(scores).all():
        raise RuntimeError("Predicted grade probabilities are nonfinite")
    return scores


def fit(train, test, fold_ids, fold, seed, dataset, tokenizer, device, args, signature, abstract_available=None):
    valid = np.flatnonzero(fold_ids == fold)
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    held_doi = set(doi.iloc[valid]) - {""}
    rows = np.flatnonzero((fold_ids != fold) & ~doi.isin(held_doi).to_numpy())
    valid_ids = train.id.iloc[valid].to_numpy(dtype=str)
    test_ids = test.id.to_numpy(dtype=str)
    folder = args.output
    path = folder / f"graded_fold{fold}_seed{seed}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["valid_ids"], valid_ids)
            np.testing.assert_array_equal(saved["test_ids"], test_ids)
            if saved["signature"].item() != signature:
                raise ValueError(f"Checkpoint signature differs: {path}")
        return

    aligned._seed_everything(seed + fold * 1000)
    model = GradeModel(use_adapter=args.use_adapter, scibert=args.scibert, full_encoder=args.full_encoder).to(device)
    if args.full_encoder and args.batch <= 4:
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    loader = aligned._loader(Subset(dataset, rows.tolist()), tokenizer, args.batch, True, device)
    accum = EFFECTIVE_BATCH // args.batch
    total_steps = math.ceil(len(loader) / accum) * EPOCHS
    opt = torch.optim.AdamW(params, lr=2e-5, weight_decay=.01)
    scheduler = get_linear_schedule_with_warmup(opt, max(1, int(.1 * total_steps)), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    neighbors = hard_neighbors(train.iloc[rows]) if args.hard_pairs else None
    rng = np.random.default_rng(seed + fold * 1000)
    paper_count = len(train) + len(test)
    print(f"Grade model fold {fold}/5 seed {seed} | train {len(rows)} | adapter={args.use_adapter} | SciBERT={args.scibert}", flush=True)
    for epoch in range(1, EPOCHS + 1):
        if neighbors is not None:
            ordered, flags = epoch_pairs(rows, neighbors, rng)
            loader = aligned._loader(Subset(dataset, ordered.tolist()), tokenizer, args.batch, False, device)
            print(f"Fold {fold} epoch {epoch}: {int(flags.sum())} hard pairs", flush=True)
        if abstract_available is not None:
            use_abstract = abstract_available[rows] & (rng.random(len(rows)) < .55)
            epoch_rows = rows + paper_count * use_abstract
            loader = aligned._loader(Subset(dataset, epoch_rows.tolist()), tokenizer, args.batch, True, device)
            print(f"Fold {fold} epoch {epoch}: {int(use_abstract.sum())} compact abstracts", flush=True)
        if args.author_dropout:
            hide_authors = rng.random(len(rows)) < .5
            epoch_rows = rows + paper_count * hide_authors
            loader = aligned._loader(Subset(dataset, epoch_rows.tolist()), tokenizer, args.batch, True, device)
            print(f"Fold {fold} epoch {epoch}: {int(hide_authors.sum())} titles without authors", flush=True)
        if args.listwise and epoch != 2:
            ordered = venue_batches(rows, train.venue.iloc[rows].to_numpy(), args.batch, rng)
            loader = aligned._loader(Subset(dataset, ordered.tolist()), tokenizer, args.batch, False, device)
        if args.listwise and epoch == 2:
            loader = aligned._loader(Subset(dataset, rows.tolist()), tokenizer, args.batch, True, device)
        model.train()
        opt.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=device)
        for idx, batch in enumerate(loader):
            targets = batch.pop("targets").to(device, non_blocking=True)
            inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**inputs)
            loss = grade_loss(logits, targets[:, 0])
            if args.probability_objective in ("ranked_probability", "coverage_hurdle"):
                loss = probability_loss(logits, targets[:, 0], args.probability_objective)
            if args.listwise:
                loss = loss + .5 * listwise_loss(logits, targets[:, 0])
            if neighbors is not None:
                offset = idx * (args.batch // 2)
                batch_flags = flags[offset:offset+len(targets)//2]
                loss = loss + .30 * hard_pair_loss(logits, targets[:, 0], batch_flags)
            window = min(accum, len(loader) - idx // accum * accum)
            scaler.scale(loss / window).backward()
            total_loss += loss.detach() * len(targets)
            if (idx + 1) % accum == 0 or idx + 1 == len(loader):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(params, 1.)
                prior_scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= prior_scale:
                    scheduler.step()
                opt.zero_grad(set_to_none=True)
            if (idx + 1) % 200 == 0:
                print(f"Fold {fold} seed {seed} epoch {epoch} batch {idx+1}/{len(loader)}", flush=True)
        value = float(total_loss) / len(rows)
        if not math.isfinite(value):
            raise RuntimeError(f"Nonfinite grade loss for fold {fold}")
        print(f"Fold {fold} seed {seed} epoch {epoch}/{EPOCHS}: loss {value:.5f}", flush=True)

    evaluation_batch = max(args.batch, 8)
    val_loader = aligned._loader(Subset(dataset, valid.tolist()), tokenizer, evaluation_batch, False, device)
    test_rows = np.arange(len(train), paper_count)
    test_loader = aligned._loader(Subset(dataset, test_rows.tolist()), tokenizer, evaluation_batch, False, device)
    out_valid = iterate(model, val_loader, device, args.probability_objective)
    out_test = iterate(model, test_loader, device, args.probability_objective)
    extra = {}
    if args.author_dropout:
        for name, indices in (("valid", valid), ("test", test_rows)):
            authorless_rows = (indices + paper_count).tolist()
            authorless = aligned._loader(Subset(dataset, authorless_rows), tokenizer, evaluation_batch, False, device)
            extra[name + "_authorless"] = iterate(model, authorless, device)
    if abstract_available is not None:
        for name, indices, title_grade in (("valid", valid, out_valid), ("test", test_rows, out_test)):
            use_abstract = abstract_available[indices]
            augmented_rows = indices[use_abstract] + paper_count
            augmented_grades = title_grade.copy()
            if len(augmented_rows):
                augmented = aligned._loader(Subset(dataset, augmented_rows.tolist()), tokenizer, evaluation_batch, False, device)
                augmented_grades[use_abstract] = iterate(model, augmented, device)
            extra[name + "_title"] = title_grade.copy()
            extra[name + "_abstract"] = augmented_grades
            title_grade[:] = .60 * title_grade + .40 * augmented_grades
    part = path.with_suffix(".part")
    with part.open("wb") as f:
        np.savez_compressed(f, signature=signature, valid_ids=valid_ids, test_ids=test_ids,
                            valid=out_valid, test=out_test, **extra)
    part.replace(path)
    print(f"Saved {path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--batch", type=int, choices=(2, 4, 8, 16), default=8)
    parser.add_argument("--no-adapter", action="store_true")
    parser.add_argument("--scibert", action="store_true")
    parser.add_argument("--hard-pairs", action="store_true")
    parser.add_argument("--abstract-sentences", action="store_true")
    parser.add_argument("--listwise", action="store_true")
    parser.add_argument("--author-dropout", action="store_true", help="Hide author names for half of the training views")
    parser.add_argument("--probability-objective", choices=("control", "ranked_probability", "coverage_hurdle"))
    args = parser.parse_args()
    if not set(args.folds) <= {1, 2, 3, 4, 5} or len(args.folds) != len(set(args.folds)):
        parser.error("Expected unique fold indices from 1 to 5")
    training_modes = (args.scibert, args.hard_pairs, args.abstract_sentences, args.listwise, args.author_dropout)
    if sum(training_modes) > 1:
        parser.error("Select one alternative training mode")
    if args.probability_objective and (any(training_modes) or not args.no_adapter):
        parser.error("Use --probability-objective with --no-adapter and without other training modes")
    args.full_encoder = any(training_modes)
    args.use_adapter = not args.no_adapter and not args.full_encoder
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA runtime missing")
    torch.set_num_threads(2)
    device = torch.device("cuda")
    project = args.project
    args.output.mkdir(parents=True, exist_ok=True)
    train, test, folds, _, _ = aligned._load_inputs(project / "data/train.csv", project / "data/Test.csv",
        project / "data/abstract_matches.csv", project / "references/bge_oof_folds.csv")
    name, revision = (SCIBERT, SCIBERT_REVISION) if args.scibert else (aligned.MODEL_NAME, aligned.MODEL_REVISION)
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True)
    papers = pd.concat([train, test], ignore_index=True)
    separator = tokenizer.sep_token or "[SEP]"
    if args.scibert:
        texts = [f"Title: {row.title} {separator} Venue: {row.venue}" for row in papers.itertuples(index=False)]
    else:
        texts = [aligned._paper_text(row, separator) for _, row in papers.iterrows()]
    targets = np.zeros((len(papers), 2), dtype=np.float32)
    targets[:len(train), 0] = (train.Label.to_numpy() - 1) / 4
    targets[:len(train), 1] = train.Label.to_numpy() > 1
    dataset = aligned.PaperDataset(tokenizer, texts, targets, aligned.MAX_LENGTH_TITLE)
    abstract_available = None
    if args.abstract_sentences:
        dataset, abstract_available = with_abstract_views(papers, project, tokenizer, texts, targets, dataset)
    if args.author_dropout:
        without_authors = [f"Title: {row.title} {separator} Venue: {row.venue}; Year: {row.year}"
                           for row in papers.itertuples(index=False)]
        authorless = aligned.PaperDataset(tokenizer, without_authors, targets, aligned.MAX_LENGTH_TITLE)
        dataset = ConcatDataset((dataset, authorless))
    description = {
        "model": name, "revision": revision,
        "adapter": ADAPTER if args.use_adapter else None,
        "adapter_revision": ADAPTER_REVISION if args.use_adapter else None,
        "epochs": EPOCHS, "batch": args.batch,
        "layers": "all" if args.full_encoder else UPPER_LAYERS,
        "hard_pairs": args.hard_pairs, "abstract_sentences": args.abstract_sentences, "listwise": args.listwise,
        "input": "title and venue" if args.scibert else "title, venue, year, authors",
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "train_sha256": sha256((project / "data/train.csv").read_bytes()).hexdigest(),
    }
    if args.author_dropout:
        description["author_dropout"] = .5
        description["reference_folds_sha256"] = sha256((project / "references/bge_oof_folds.csv").read_bytes()).hexdigest()
        description["test_sha256"] = sha256((project / "data/Test.csv").read_bytes()).hexdigest()
    if args.probability_objective:
        description["probability_objective"] = args.probability_objective
        description["reference_folds_sha256"] = sha256((project / "references/bge_oof_folds.csv").read_bytes()).hexdigest()
        description["test_sha256"] = sha256((project / "data/Test.csv").read_bytes()).hexdigest()
    signature = json.dumps(description, sort_keys=True)
    for fold in args.folds:
        for seed in args.seeds:
            fit(train, test, folds, fold, seed, dataset, tokenizer, device, args, signature, abstract_available)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
