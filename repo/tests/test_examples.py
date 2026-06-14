from examples.generate_model_risk_pack import build_model_risk_pack


def test_model_risk_pack_builder_is_importable():
    assert callable(build_model_risk_pack)
