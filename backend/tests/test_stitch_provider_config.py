from llm import MODEL_PROVIDER, STITCH_MODELS, Llm, get_stitch_model_id


def test_stitch_models_are_registered_under_the_stitch_provider() -> None:
    assert STITCH_MODELS == {
        Llm.STITCH_GEMINI_3_8_FLASH,
        Llm.STITCH_GEMINI_3_5_FLASH_LITE,
    }
    for model in STITCH_MODELS:
        assert MODEL_PROVIDER[model] == "stitch"


def test_stitch_model_ids_map_to_the_mcp_model_ids() -> None:
    assert get_stitch_model_id(Llm.STITCH_GEMINI_3_8_FLASH) == "GEMINI_3_8_FLASH"
    assert (
        get_stitch_model_id(Llm.STITCH_GEMINI_3_5_FLASH_LITE)
        == "GEMINI_3_5_FLASH_LITE"
    )
    assert get_stitch_model_id(Llm.GEMINI_3_FLASH_PREVIEW_HIGH) is None
