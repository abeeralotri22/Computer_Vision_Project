# Real-Time AR Word Search Solver

Classical Computer Vision فقط (OpenCV + NumPy): بلا ML/DL ولا OCR جاهز.

## التشغيل
    pip install -r requirements.txt
    python -m ar_wordsearch --source 0 --words words.txt                 # كاميرا حية، كلمات مستقيمة
    python -m ar_wordsearch --source video.mp4 --words words.txt         # ملف فيديو (أو مجلد صور)
    python -m ar_wordsearch --source 0 --words words.txt --mode free     # B2: كلمات تنعطف (وصلة)
    python -m ar_wordsearch --source 0 --words words_ar.txt --lang ar    # B1: حروف عربية منفصلة

خيارات أخرى: `--mirror` لكاميرات الويب التي تعكس الصورة، `--denoise gaussian|median|bilateral`، `--scale` لحجم النافذة.

## المفاتيح
`q` خروج · `p` إيقاف مؤقت · `s` snapshot · `r` Reset · `d` Debug · `b` الصورة الثنائية ·
`v` تحقق من الزوايا · `l` تسجيل قياس (results/t4/live_log.csv) · `n` المسار البديل التالي (وضع free)

## الأدوات والتجارب
    python tools/make_sheet.py --size 12              # ورقة إنكليزية للطباعة
    python tools/make_sheet_free.py --size 12         # ورقة بكلمات منعطفة (B2)
    python tools/make_sheet_ar.py --size 10           # ورقة عربية (B1) + words_ar.txt
    python tools/make_templates.py / make_templates_ar.py   # توليد قوالب الحروف (تحتاج Pillow)
    python experiments/t6_compare.py                  # T6: مقارنة الوحدات من الصفر مع OpenCV
    python experiments/b2_performance.py              # B2: زمن البحث
    python experiments/b1_arabic.py                   # B1: الدقة، Confusion Matrix، أصغر خلية
    python -m pytest                                  # كل الاختبارات

## الخريطة
| المهمة | الملفات |
|---|---|
| T1 | `source.py` `preprocess.py` `timing.py` |
| T2 | `grid.py` |
| T3 | `reader.py` `similar_letters.py` `search.py` `letter_voting.py` |
| T4 | `states.py` `tracker.py` `visibility.py` `limits.py` |
| T5 | `overlay.py` `app.py` |
| T6 (اختياري) | `scratch/` + `docs/T6_answers.md` |
| B1 | `arabic.py` `ar_templates.npz` `recognizers.py` `textrender.py` |
| B2 | `freepath.py` (Trie + Backtracking) |
