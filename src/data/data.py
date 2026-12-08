"""Validated input loading, including the supplied unquoted test author lists."""
import pandas as pd
from pathlib import Path
import csv

def _check_repair_csv_rows(reader, columns, known_venues=None,  train=True): 
    """Detect error in CSV,  invalid label and fix the format error"""
    rows = []
    repairs = []
    
    # Check header: 
    header = next(reader)
    if header != columns:
        raise ValueError(f"CSV header mismatch. Expected {columns}, got {header}.")
    
    venues = {venue.strip() for venue in known_venues} if known_venues is not None else set()
    for row in reader: 
        if len(row) < len(columns):
            raise ValueError(f"Line {reader.line_num}: need {len(columns)} features, currently has {len(row)}.")
        
        # Fix the format error
        if len(row) > len(columns):
            location = f'CSV line{reader.line_num}, paper ID {row[0]}'
            
            if train:
                raise ValueError(
                    f"{location}: expected {len(columns)} fields in the train CSV. Found {len(row)}."
                )
                   
            if not train and not venues:
                raise ValueError(f"{location}: pass known_venues to fix this test row.")
            
            anchors = [i for i in range(2, len(row) - 3) if row[i] in venues
                        and row[i+1].isdigit() and len(row[i+1]) == 4]
            
            if len(anchors) != 1:
                raise ValueError(
                    f"{location}: expected one venue/year pair to repair the row. Found {len(anchors)}."
                )
                        
            if not row[-1].startswith(("10.", "https://", "http://")):
                raise ValueError(f"{location}: expected a DOI or URL in the last field. Found {row[-1]}.")        
            
            repairs.append({'line': reader.line_num, 'id': row[0], 'repair': f" Fix the row from lenght {len(row)} to {len(columns)}."})
            anchor = anchors[0]
            row = [row[0], ','.join(row[1: anchor]), row[anchor], row[anchor+1], ','.join(row[anchor+2: -1]), row[-1]]
        
        rows.append(row)
        
    return rows, repairs

def _validate_df(df, train_flag):
    """Validate and standardize dataframe"""
    # Check IDs 
    if df['id'].str.strip().eq('').any():
        raise ValueError("There is null ID.")
    
    duplicated_mask = df['id'].duplicated(keep=False)
    if duplicated_mask.any():
        duplicated_ids = df.loc[duplicated_mask, 'id'].unique().tolist()
        raise ValueError(f"Duplicated IDs: {duplicated_ids}.")
    
    # Convert year to numeric
    df['year'] = pd.to_numeric(df['year'].replace("", pd.NA), errors='raise')
    
    # Check Label
    if train_flag:
        df['Label'] = pd.to_numeric(df['Label'], errors='raise')
        if not df['Label'].isin([1,2,3,4,5]).all():
            raise ValueError(f'Label must be in range from 1 to 5.')
    return df

def load_input(file_path, known_venues=None, train_flag=True):
    """Load input from csv files and validate input"""
    COLUMNS = ["id", "title", "venue", "year", "authors", "doi"]
    
    if train_flag: 
        COLUMNS.append('Label')
        
    rows =[]
    repairs = []
    with Path(file_path).open(encoding='utf-8', newline='') as f: 
        reader = csv.reader(f, strict=True)
        
        # Check and fix errors in csv rows
        rows, repairs = _check_repair_csv_rows(reader, COLUMNS, known_venues, train_flag)
            
        # Validate dataframe
        df = pd.DataFrame(rows, columns=COLUMNS)
        df = _validate_df(df, train_flag)
        
        repair_logs = pd.DataFrame(data=repairs, columns=['line', 'id', 'repair'])  
    print(f"Done with {'training' if train_flag else 'test'} file.")
    return df, repair_logs
  
if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    DATA_DIR = PROJECT_ROOT / 'data'
    TRAIN_CSV = DATA_DIR / 'train.csv'
    TEST_CSV = DATA_DIR / 'Test.csv'
    
    train_df, train_repairs = load_input(TRAIN_CSV, known_venues=set(), train_flag=True)
    known_venues = set(
        train_df["venue"].dropna().astype(str).str.strip()
    ) - {""}
    test_df, test_repairs = load_input(TEST_CSV, known_venues, train_flag=False)
    
    print(train_df.shape)  # Expected: (2494, 7)
    print(test_df.shape)   # Expected: (596, 6)

    print(train_df.head())
    print(test_df.head())
    print(test_repairs.head())
