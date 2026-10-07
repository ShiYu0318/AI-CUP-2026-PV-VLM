"""模型快取的鍵：該失效時失效、不該失效時不失效（RESULTS.md §15.6）。

鍵若漏掉依賴，就會靜悄悄地拿舊模型去提交——這個專案最怕的那種錯。
鍵若太敏感，每加一個新變體所有快取就全滅，快取形同虛設。兩邊都要釘住。
"""
import importlib.util
import sys

from pvvlm.model_cache import builder_fingerprint

BASE = '''
K = 3

def _helper(x):
    return x + K

def _unused():
    return 0

def build(root=None, train_indices=(), seed=0):
    return _helper(seed)
'''


def _load(tmp_path, name, src):
    p = tmp_path / f"{name}.py"
    p.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def test_adding_an_unrelated_variant_keeps_the_key(tmp_path):
    a = builder_fingerprint(_load(tmp_path, "mc_a", BASE).build)
    b = builder_fingerprint(_load(tmp_path, "mc_b", BASE + "\ndef other():\n    return 1\n").build)
    assert a == b


def test_changing_an_unused_function_keeps_the_key(tmp_path):
    a = builder_fingerprint(_load(tmp_path, "mc_c", BASE).build)
    b = builder_fingerprint(_load(tmp_path, "mc_d", BASE.replace("return 0", "return 99")).build)
    assert a == b


def test_changing_a_called_helper_changes_the_key(tmp_path):
    a = builder_fingerprint(_load(tmp_path, "mc_e", BASE).build)
    b = builder_fingerprint(_load(tmp_path, "mc_f", BASE.replace("x + K", "x * K")).build)
    assert a != b


def test_changing_a_referenced_constant_changes_the_key(tmp_path):
    a = builder_fingerprint(_load(tmp_path, "mc_g", BASE).build)
    b = builder_fingerprint(_load(tmp_path, "mc_h", BASE.replace("K = 3", "K = 4")).build)
    assert a != b
