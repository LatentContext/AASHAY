"""Runs test files without pytest (plain test_* functions and unittest classes).
   python3 -I aashay/tests/run_all.py                                  # every test_*.py of aashay/tests
   python3 -I aashay/tests/run_all.py DIR [test_a.py test_b.py ...]    # the test files of another folder (it is put on sys.path), optionally only the named ones"""
import importlib.util, io, os, sys, traceback, unittest
here = os.path.dirname(os.path.abspath(__file__)); target = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else here; only = set(sys.argv[2:])
sys.path.insert(0, target); failed = ran = 0
for name in sorted(f for f in os.listdir(target) if f.startswith("test_") and f.endswith(".py") and (not only or f in only)):
    spec = importlib.util.spec_from_file_location(name[:-3], os.path.join(target, name)); mod = importlib.util.module_from_spec(spec)
    try: spec.loader.exec_module(mod)
    except Exception: failed += 1; ran += 1; print("FAIL (import)", name); traceback.print_exc(); continue
    for fn in sorted(n for n in dir(mod) if n.startswith("test_") and callable(getattr(mod, n)) and not isinstance(getattr(mod, n), type)):
        ran += 1
        try: getattr(mod, fn)(); print("ok  ", name, fn)
        except Exception: failed += 1; print("FAIL", name, fn); traceback.print_exc()
    for cls in [getattr(mod, n) for n in dir(mod) if isinstance(getattr(mod, n), type) and issubclass(getattr(mod, n), unittest.TestCase) and getattr(mod, n).__module__ == mod.__name__]:
        res = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0).run(unittest.defaultTestLoader.loadTestsFromTestCase(cls)); ran += res.testsRun; bad = len(res.failures) + len(res.errors); failed += bad
        print(("ok  " if not bad else "FAIL"), name, cls.__name__, f"({res.testsRun} tests)")
        for _, tb in res.failures + res.errors: print(tb[-600:])
print(f"{ran - failed} passed, {failed} failed"); sys.exit(1 if failed else 0)
