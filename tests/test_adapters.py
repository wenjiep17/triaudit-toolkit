import pytest
from triaudit.adapters import accounting_ratios,extract_pdf
from triaudit.data import validate


def test_accounting_ratios():
    prev={'revenue':100.,'receivables':20.,'cost_of_sales':60.}
    cur={'revenue':125.,'receivables':30.,'cost_of_sales':75.,'net_income':10.,'operating_cash_flow':7.,'total_assets':100.}
    result=accounting_ratios(cur,prev)
    assert result['DSRI']==pytest.approx(1.2)
    assert result['SGI']==pytest.approx(1.25)
    assert result['GMI']==pytest.approx(1.)
    assert result['TATA']==pytest.approx(.03)
    assert result['LVGI'] is None
    assert accounting_ratios({'revenue':1},{'revenue':0})['SGI'] is None


def test_digital_pdf(tmp_path):
    pytest.importorskip('pdfplumber'); canvas=pytest.importorskip('reportlab.pdfgen.canvas')
    file=tmp_path/'example.pdf'; c=canvas.Canvas(str(file)); c.drawString(72,700,'Fair value estimates'); c.drawString(72,600,'Supporting table'); c.save()
    doc=extract_pdf(file,{'heading':'Fair value estimates','table':'Supporting table','absent':'not there'})
    assert 'Fair value' in doc['text']
    assert set(doc['pages'][0]['boxes'])=={'heading','table'}
    assert validate([{'id':'pdf','year':2020,**doc}])
