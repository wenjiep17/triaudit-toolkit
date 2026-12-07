"""Trimodal audit research toolkit."""
from .model import Config
from .estimator import TriAudit
from .data import read_jsonl, write_jsonl, temporal_split
from .adapters import accounting_ratios, extract_pdf
__version__ = '0.1.0'
__all__ = ['Config','TriAudit','read_jsonl','write_jsonl','temporal_split','accounting_ratios','extract_pdf']
