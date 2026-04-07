from deep_fake_camera.core.config import AppConfig


def test_example_config_points_to_avatar_asset() -> None:
    config = AppConfig.example()

    assert config.avatar.base_image.name == "thispersondoesnotexist.jpeg"
    assert config.avatar.rig_file is not None
    assert config.avatar.rig_file.name == "example-rig.yaml"
    assert config.lighting.mode == "postprocess"
    assert config.output.target == "preview"
