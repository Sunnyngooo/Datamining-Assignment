"""Huấn luyện baseline/model với cùng split; lưu artifacts và config.
Scaffold only; the experiment pipeline is not implemented yet.
"""
import argparse


def main():
    parser = argparse.ArgumentParser(description='Starter entry point: train (not implemented yet).')
    parser.add_argument('--config', default='configs/base.yaml')
    parser.add_argument('--model-config', required=True)
    parser.add_argument('--run-id', required=True)
    parser.parse_args()
    parser.exit(2, 'train is not implemented yet; this is a starter entry point.\n')


if __name__ == '__main__':
    main()
