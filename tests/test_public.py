import subprocess
import sys

import pytest

import mundus


def run(code: str) -> None:
    subprocess.run([sys.executable, "-c", code], check=True)


def test_importing_the_package_and_asking_for_help_load_no_models():
    heavy = "{'torch', 'diffusers', 'transformers', 'orb', 'fornax', 'huggingface_hub'}"
    run(f"import sys, mundus, mundus.sample; mundus.sample.build_parser(); assert {heavy}.isdisjoint(sys.modules)")


def test_the_pipeline_and_the_models_load_no_image_libraries_until_they_run():
    heavy = "{'diffusers', 'transformers', 'orb', 'fornax', 'cv2'}"
    run(
        "import sys, torch; from mundus import DevModel, FastModel, MundusPipeline; "
        "DevModel('.'), FastModel('.'); assert not torch.cuda.is_initialized(); "
        f"assert {heavy}.isdisjoint(sys.modules), {heavy} & set(sys.modules)"
    )


def test_every_public_name_is_there():
    for name in mundus.__all__:
        assert getattr(mundus, name) is not None
    with pytest.raises(AttributeError, match="no attribute 'nothing'"):
        _ = mundus.nothing


def test_every_error_is_one_family():
    errors = [getattr(mundus, name) for name in mundus.__all__ if name.endswith("Error")]
    assert len(errors) == 7
    assert all(issubclass(error, mundus.MundusError) for error in errors)
