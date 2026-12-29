"""Phase 46 tests: Facebook-safe original packaging (no WhatsApp brand on cover, uncut word-boundary titles,
exact opening speaker on cover, non-black living atmospheric backdrop + progress bar + typing status),
advertiser-safe opening 30s filter, and punchy trailing goodbye trim."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from backend.image_engine.chat_story_renderer import (
    render_chat_story_thumbnail,
    render_chat_story_video,
)
from backend.llm.chat_story_director import (
    ChatCharacterSpec,
    ChatMessageItem,
    _clean_word_title,
    _soften_opening_for_fb_safety,
    _trim_trailing_goodbye_bloat,
)


def test_clean_word_title_never_cuts_mid_word_or_dangling_preposition() -> None:
    t1 = _clean_word_title("Ep 2: Un ruido raro de rasguños detrás del armario a medianoche", max_chars=44)
    assert not t1.lower().endswith((" del", " de", " la", " el"))
    assert "rasguños" in t1.lower()
    t2 = _clean_word_title("Ep 1: Un espejo del baño que aparece empañado de noche", max_chars=44)
    assert "empañad" not in t2 or "empañado" in t2


def test_fb_opening_safety_softener_and_punchy_goodbye_trim() -> None:
    msgs = [
        ChatMessageItem(index=0, kind="message", speaker="Teo", text_es="No puedo, mis papás me van a matar"),
        ChatMessageItem(index=1, kind="message", speaker="Cami", text_es="Maldición, qué diablos pasó ahí"),
        ChatMessageItem(index=2, kind="message", speaker="Luqui", text_es="No sean idiotas y revisen ya"),
    ]
    safe = _soften_opening_for_fb_safety(msgs, opening_window=14)
    assert "matar" not in safe[0].text_es.lower() and "castigar" in safe[0].text_es.lower()
    assert "maldición" not in safe[1].text_es.lower() and "rayos" in safe[1].text_es.lower()
    assert "idiotas" not in safe[2].text_es.lower() and "exagerados" in safe[2].text_es.lower()

    # Build a 20-line conversation ending with 6 bloated sleepy-goodbye filler bubbles
    long_msgs = [
        ChatMessageItem(index=i, kind="message", speaker="Teo", text_es=f"Pista lógica número {i}")
        for i in range(14)
    ] + [
        ChatMessageItem(index=14, kind="system_event", speaker="", text_es="Abuela Rosa salió del grupo"),
        ChatMessageItem(index=15, kind="message", speaker="Teo", text_es="Jaja buenas noches a todos"),
        ChatMessageItem(index=16, kind="message", speaker="Cami", text_es="A descansar todos sin sustos"),
        ChatMessageItem(index=17, kind="message", speaker="Luqui", text_es="Que duerman bien, necesito manzanilla"),
        ChatMessageItem(index=18, kind="message", speaker="Teo", text_es="Nos vemos mañana en el recreo"),
        ChatMessageItem(index=19, kind="message", speaker="Cami", text_es="Descansen y hasta mañana"),
    ]
    trimmed = _trim_trailing_goodbye_bloat(long_msgs)
    assert len(trimmed) < len(long_msgs)
    # System exit preserved + kept max 2 closing lines!
    assert any(m.kind == "system_event" for m in trimmed)
    assert len(trimmed) == 17


def test_atmospheric_backdrop_video_and_brand_safe_cover_render(tmp_path: Path) -> None:
    chars = [
        ChatCharacterSpec(name="Cami", slug="cami", side="right", gender="female"),
        ChatCharacterSpec(name="Teo", slug="teo", side="left", gender="male"),
    ]
    msgs = [
        ChatMessageItem(index=0, kind="message", speaker="Teo", text_es="No hagas ruido, algo rasca mi armario", timestamp_label="02:07"),
        ChatMessageItem(index=1, kind="message", speaker="Cami", text_es="¿Otra vez el gato de tu vecino?", timestamp_label="02:07"),
    ]

    # 1) Cover PNG uses exact opening speaker (Teo) + full title
    cover = tmp_path / "cover.png"
    render_chat_story_thumbnail(
        output_path=cover,
        title_es="Ep 2: Rasguños detrás del armario a medianoche",
        hook_quote_es=msgs[0].text_es,
        speaker=chars[1],
        genre="horror",
        part_number=2,
        aspect_ratio="9:16",
        timestamp_label="02:07",
    )
    assert cover.exists() and cover.stat().st_size > 10_000
    with Image.open(cover) as im_c:
        assert im_c.size == (1080, 1920)

    # 2) Video render produces non-pure-black living atmospheric backdrop above/below the strip!
    out_mp4 = tmp_path / "story.mp4"
    work_dir = tmp_path / "work"
    res = render_chat_story_video(
        messages=msgs,
        message_durations_s=[1.2, 1.2],
        characters=chars,
        avatar_paths={},
        output_path=out_mp4,
        work_dir=work_dir,
        group_name_es="Los de Siempre",
        aspect_ratio="9:16",
        layout_mode="viral_strip",
        fps=15,
        story_title_es="Rasguños detrás del armario",
        genre="horror",
        part_number=2,
    )
    assert res["rendered"] is True and out_mp4.exists()
    # Verify rendered frame top region is moody atmospheric gradient (NOT flat (0,0,0) black void!)
    hold_png = work_dir / "chat_frames" / "m0000_hold.png"
    assert hold_png.exists()
    with Image.open(hold_png) as im_f:
        top_px = im_f.getpixel((200, 180))
        assert sum(top_px[:3]) > 15  # atmospheric midnight glow, not dead (0,0,0) black!
