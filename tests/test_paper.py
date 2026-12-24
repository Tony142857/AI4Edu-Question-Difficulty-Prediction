from paper import summarize, printable
import pytest

@pytest.mark.parametrize("levels,classes,counts", [([0,1,2,3,4],5,[2,1,2]), ([0,1,2],3,[1,1,1])])
def test_grouping(levels,classes,counts):
    p=[dict(level=x,score=x/classes,level_name_zh=str(x)) for x in levels]
    data,bands,top,msg=summarize(["<script>"]*len(p),p,classes,20)
    assert list(bands)==counts
    assert top.iloc[0]["题号"]==classes
    report=printable(data,bands,top,msg,"test",20,"难度","")
    assert "<script>" not in report and "&lt;script&gt;" in report

def test_stable_order_and_target():
    p=[dict(level=1,score=.5,level_name_zh="中等")]*7
    data,bands,top,msg=summarize(["a"]*7,p,3,50)
    assert list(top["题号"])==[1,2,3,4,5]
    assert "还差 4 道" in msg
    with pytest.raises(ValueError):
        summarize([],[],3,0)

