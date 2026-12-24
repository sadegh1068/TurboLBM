def test_every_public_class_and_function_has_a_docstring(lb):
    missing = [name for name in lb.__all__ if callable(getattr(lb, name)) and not (getattr(lb, name).__doc__ or "").strip()]
    assert not missing, f"no docstring: {missing}"
