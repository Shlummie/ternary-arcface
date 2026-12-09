"""Independent protocol checks against the pinned official implementation."""
import ast
from pathlib import Path
import numpy as np
import pytest
from ternary_arcface.eval.verification import evaluate_pairs, normalize_embeddings, cosine_comparison

ROOT = Path(__file__).resolve().parents[1]


def official_calculate_roc():
    tree = ast.parse((ROOT/"docs/upstream/verification.py.txt").read_text(encoding="utf-8"))
    selected = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ["calculate_roc","calculate_accuracy"]]
    class LFold:
        def __init__(self,n_splits=10,shuffle=False):
            assert shuffle is False
            self.n_splits=n_splits
        def split(self,indices):
            for test in np.array_split(indices,self.n_splits):
                yield np.setdiff1d(indices,test),test
    namespace = {"np":np,"LFold":LFold}
    exec(compile(ast.Module(body=selected,type_ignores=[]),"pinned_official_protocol","exec"),namespace)
    return namespace["calculate_roc"]


def test_matches_official_protocol_with_nontrivial_errors():
    rng = np.random.default_rng(21)
    embeddings = normalize_embeddings(rng.normal(size=(200,32)))
    labels = rng.random(100)>.5
    result = evaluate_pairs(embeddings,labels)
    _,_,accuracy = official_calculate_roc()(np.arange(0,4,.01),embeddings[0::2],embeddings[1::2],labels,nrof_folds=10)
    np.testing.assert_allclose([f["accuracy_percent"] for f in result["folds"]],100*accuracy,atol=0,rtol=0)
    assert result["accuracy_percent"] == pytest.approx(accuracy.mean()*100)
    assert result["std_percent"] == pytest.approx(accuracy.std()*100)


def test_test_fold_labels_do_not_select_its_threshold():
    rng = np.random.default_rng(13)
    embeddings = normalize_embeddings(rng.normal(size=(200,8)))
    labels = np.tile([True,False],50)
    before = evaluate_pairs(embeddings,labels)["folds"][0]
    labels[:10] = ~labels[:10]
    after = evaluate_pairs(embeddings,labels)["folds"][0]
    assert before["threshold_squared_l2"] == after["threshold_squared_l2"]


def test_normalization_and_cosine_known_angles():
    original = np.array([[3.,4.],[0.,2.]])
    np.testing.assert_allclose(np.linalg.norm(normalize_embeddings(original),axis=1),1)
    assert cosine_comparison(original,original*5)["cosine_min"] == pytest.approx(1)
    assert cosine_comparison(np.array([[1.,0.]]),np.array([[0.,1.]]))["cosine_mean"] == pytest.approx(0)
    with pytest.raises(ValueError,match="Zero"):
        normalize_embeddings(np.zeros((1,512)))
    with pytest.raises(ValueError):
        normalize_embeddings(np.array([[np.nan,1.]]))


def test_rejects_unnormalized_or_mismatched_embeddings():
    with pytest.raises(ValueError,match="normalized"):
        evaluate_pairs(np.ones((20,4)),np.zeros(10,dtype=bool))
    with pytest.raises(ValueError,match="Pair count"):
        evaluate_pairs(np.ones((19,4)),np.zeros(10,dtype=bool))
