import pytest
import torch
from triaudit import TriAudit, Config, temporal_split
from triaudit.synthetic import generate

@pytest.fixture(scope='session')
def partitions():
    torch.set_num_threads(1)
    return temporal_split(generate('finance',800,0),2015,2017)

@pytest.fixture(scope='session')
def fitted(partitions):
    return TriAudit(Config(epochs=2)).fit(*partitions[:2])
