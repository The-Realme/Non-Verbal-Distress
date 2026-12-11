import pytest
from silentcare_audio.metadata import parse_filename

def test_parse_filename_case_insensitive():
    assert parse_filename("s01_Anger_Low_02.WAV") == {"speaker_id":"S01","label":"anger","intensity":"low","recording_index":2}

@pytest.mark.parametrize("name",["S1_anger_low_02.wav","S01_sadness_low_02.wav","S01_anger_medium_02.wav","bad.wav"])
def test_invalid_names_are_rejected(name):
    with pytest.raises(ValueError): parse_filename(name)
