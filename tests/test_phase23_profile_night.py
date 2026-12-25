from PIL import Image

from backend.audio_engine.sync_quality import still_profile_runs
from backend.llm.scene import night_candidate, night_exterior, scene_request


def test_slow_profile_drift_does_not_hide_weak_articulation():
    # Natural profile with lips held slightly apart through a whole line.
    samples = [(i, 75, 39, 2.7 + min(i, 31-i)*.11, -4) for i in range(32)]
    assert list(still_profile_runs(samples, set(), 32)) == [list(range(32))]
    for boundary in ({16}, {10, 22}):
        assert not list(still_profile_runs(samples, boundary, 32))
    for changes in (samples[:15]+samples[16:], [(i, -75 if i < 16 else 75, w, g, r)
                                             for i, _, w, g, r in samples],
                    [(i, 75, 39, 2.6 + (i % 4)*.6, 2) for i in range(32)]):
        assert not list(still_profile_runs(changes, set(), 32))


def test_night_grade_is_scoped_and_protects_faces_and_lights(tmp_path):
    assert night_exterior(scene_request("En la calle frente al hotel de noche"))
    for prompt in ("Frente al hotel de día", "Dentro del hotel de noche", "Frente al hotel al atardecer"):
        assert not night_exterior(scene_request(prompt))
    src, dest = tmp_path/"frame.png", tmp_path/"night.png"
    im = Image.new("RGB", (240, 180), (156, 140, 118))
    im.putpixel((2, 2), (255, 252, 240))
    im.save(src)
    assert night_candidate(src, dest, [(60, 40, 138, 150)], confirmed=True)
    with Image.open(dest) as result:
        assert result.getpixel((2, 2)) == im.getpixel((2, 2))
        assert result.getpixel((99, 90))[0] > 140
        assert result.getpixel((235, 150))[0] < 100
    Image.new("RGB", im.size, (15, 20, 28)).save(src)
    assert not night_candidate(src, dest, [])
    Image.new("RGB", im.size, (90, 90, 90)).save(src)
    assert not night_candidate(src, dest, [], confirmed=True)
