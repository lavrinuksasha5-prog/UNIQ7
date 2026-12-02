import asyncio
import io
import math
import os
import random
import uuid
import zipfile
from datetime import datetime, timedelta

import numpy as np
import piexif
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

# --- НАСТРОЙКИ ---
TOKEN = os.getenv("BOT_TOKEN")
MIN_COPIES = 1
MAX_COPIES = 30

bot = Bot(token=TOKEN)
dp = Dispatcher()

# Временные буферы в памяти
album_buffer: dict[str, list[Message]] = {}
pending_jobs: dict[int, dict] = {}


# =====================================================================
# --- РАНДОМНЫЕ ИМЕНА ---
# =====================================================================
def generate_random_id(length: int | None = None) -> str:
    """Генерирует короткое случайное имя файла/архива (буквы + цифры)."""
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789"
    size = length if length is not None else random.choice([7, 8, 9, 10])
    return "".join(random.choices(alphabet, k=size))


def extract_copies_from_text(text: str | None) -> int | None:
    """Извлекает число копий из подписи или сообщения (от 1 до MAX_COPIES)."""
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.isdigit():
        val = int(cleaned)
        if MIN_COPIES <= val <= MAX_COPIES:
            return val
    # Также поддерживаем число в конце подписи, например 'Н 10'
    parts = cleaned.split()
    if parts and parts[-1].isdigit():
        val = int(parts[-1])
        if MIN_COPIES <= val <= MAX_COPIES:
            return val
    return None


def copies_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="1", callback_data="copies:1"),
                InlineKeyboardButton(text="5", callback_data="copies:5"),
                InlineKeyboardButton(text="10", callback_data="copies:10"),
                InlineKeyboardButton(text="20", callback_data="copies:20"),
                InlineKeyboardButton(text="30", callback_data="copies:30"),
            ]
        ]
    )


# =====================================================================
# --- ГЕНЕРАЦИЯ НОВЫХ МЕТАДАННЫХ (EXIF) ---
# =====================================================================
def _to_rational(value: float, scale: int = 100) -> tuple[int, int]:
    return (max(0, int(round(abs(value) * scale))), scale)


def _deg_to_dms(deg: float) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    deg_abs = abs(deg)
    d = int(deg_abs)
    m_float = (deg_abs - d) * 60.0
    m = int(m_float)
    s_float = (m_float - m) * 60.0
    s = max(0, min(5999, int(round(s_float * 100))))
    return ((d, 1), (m, 1), (s, 100))


def generate_random_exif() -> bytes:
    """Создаёт свежий валидный EXIF-блок без старых данных."""
    devices = [
        (b"Apple", b"iPhone 14 Pro", b"17.5"),
        (b"Apple", b"iPhone 15 Pro", b"17.6"),
        (b"Apple", b"iPhone 16", b"18.1"),
        (b"Samsung", b"Galaxy S23 Ultra", b"S918BXXU5CXE1"),
        (b"Samsung", b"Galaxy S24", b"S921BXXU2AXE1"),
        (b"Google", b"Pixel 8 Pro", b"AP2A.240905.003"),
        (b"Xiaomi", b"13 Pro", b"23021RAA2Y"),
    ]
    make, model, software = random.choice(devices)

    days_ago = random.randint(1, 365 * 2)
    seconds_offset = random.randint(0, 86399)
    dt = datetime.now() - timedelta(days=days_ago, seconds=seconds_offset)
    date_str = dt.strftime("%Y:%m:%d %H:%M:%S").encode("ascii")

    regions = [
        (48.0, 55.0, 18.0, 38.0),
        (37.0, 46.0, -9.0, 25.0),
        (34.0, 44.0, -118.0, -74.0),
    ]
    lat_min, lat_max, lon_min, lon_max = random.choice(regions)
    lat = random.uniform(lat_min, lat_max)
    lon = random.uniform(lon_min, lon_max)

    exif_dict = {
        "0th": {
            piexif.ImageIFD.Make: make,
            piexif.ImageIFD.Model: model,
            piexif.ImageIFD.Software: software,
            piexif.ImageIFD.DateTime: date_str,
            piexif.ImageIFD.Orientation: 1,
            piexif.ImageIFD.ImageDescription: uuid.uuid4().hex[:16].encode("ascii"),
        },
        "Exif": {
            piexif.ExifIFD.DateTimeOriginal: date_str,
            piexif.ExifIFD.DateTimeDigitized: date_str,
            piexif.ExifIFD.ExposureTime: (1, random.choice([125, 250, 500, 1000])),
            piexif.ExifIFD.FNumber: _to_rational(random.choice([1.6, 1.8, 2.0, 2.2, 2.8]), 10),
            piexif.ExifIFD.ISOSpeedRatings: random.choice([64, 100, 200, 400]),
            piexif.ExifIFD.FocalLength: (random.choice([24, 26, 35, 50, 70]), 1),
        },
        "GPS": {
            piexif.GPSIFD.GPSLatitudeRef: b"N" if lat >= 0 else b"S",
            piexif.GPSIFD.GPSLatitude: _deg_to_dms(lat),
            piexif.GPSIFD.GPSLongitudeRef: b"E" if lon >= 0 else b"W",
            piexif.GPSIFD.GPSLongitude: _deg_to_dms(lon),
        },
    }

    try:
        return piexif.dump(exif_dict)
    except Exception:
        try:
            exif_dict.pop("GPS", None)
            return piexif.dump(exif_dict)
        except Exception:
            return b""


# =====================================================================
# --- ВИЗУАЛЬНАЯ УНИКАЛИЗАЦИЯ (В СТИЛЕ РЕДАКТОРА ИЗ ВИДЕО) ---
# =====================================================================
def safe_rotate_and_crop(img: Image.Image, angle_deg: float) -> Image.Image:
    """Наклон по градусам с обрезкой краёв, чтобы не было пустых углов."""
    if abs(angle_deg) < 0.05:
        return img

    w, h = img.size
    rotated = img.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True)

    rad = math.radians(abs(angle_deg))
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    denom1 = cos_a + (sin_a * h / w) if w else 0
    denom2 = sin_a + (cos_a * h / w) if w else 0
    if denom1 <= 0 or denom2 <= 0:
        return img

    aspect = w / h
    max_w = min(w / denom1, h / denom2) * 0.98
    new_w = max(16, int(max_w))
    new_h = max(16, int(round(new_w / aspect)))

    rw, rh = rotated.size
    left = max(0, (rw - new_w) // 2)
    top = max(0, (rh - new_h) // 2)
    right = min(rw, left + new_w)
    bottom = min(rh, top + new_h)

    return rotated.crop((left, top, right, bottom)).resize((w, h), Image.Resampling.LANCZOS)


def adjust_shadows_highlights(img: Image.Image, shadows_val: float, highlights_val: float) -> Image.Image:
    """Аналог ползунков Тени и Выделение."""
    if shadows_val == 0 and highlights_val == 0:
        return img
    arr = np.array(img, dtype=np.float32) / 255.0
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    shadow_mask = np.clip(1.0 - lum * 2.0, 0.0, 1.0)[:, :, np.newaxis]
    highlight_mask = np.clip(lum * 2.0 - 1.0, 0.0, 1.0)[:, :, np.newaxis]
    arr = arr + (shadows_val / 100.0 * shadow_mask) + (highlights_val / 100.0 * highlight_mask)
    return Image.fromarray(np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8), mode="RGB")


def apply_warmth(img: Image.Image, warmth_delta: float) -> Image.Image:
    """Аналог ползунка Тепло."""
    if abs(warmth_delta) < 0.001:
        return img
    arr = np.array(img, dtype=np.float32)
    arr[:, :, 0] = np.clip(arr[:, :, 0] * (1.0 + warmth_delta), 0, 255)
    arr[:, :, 2] = np.clip(arr[:, :, 2] * (1.0 - warmth_delta), 0, 255)
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


def apply_soft_vignette(img: Image.Image, strength_pct: int) -> Image.Image:
    """Мягкая виньетка (чтобы не затемнять углы в чёрное)."""
    if strength_pct == 0:
        return img
    w, h = img.size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    pad_x = max(1, int(w * 0.12))
    pad_y = max(1, int(h * 0.12))
    draw.ellipse((-pad_x, -pad_y, w + pad_x, h + pad_y), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=max(1, min(w, h) // 8)))
    edge_mask = ImageOps.invert(mask)

    factor = min(0.14, abs(strength_pct) / 100.0)
    overlay_color = (0, 0, 0) if strength_pct > 0 else (255, 255, 255)
    overlay = Image.new("RGB", (w, h), overlay_color)
    alpha = edge_mask.point(lambda p: int(p * factor))
    return Image.composite(overlay, img, alpha)


def apply_filter_preset(img: Image.Image, filter_name: str, intensity_pct: int) -> Image.Image:
    """Фильтры с регулируемой интенсивностью (0..100)."""
    intensity = max(0.0, min(1.0, intensity_pct / 100.0))
    if intensity <= 0.0:
        return img

    filtered = img.copy()
    if filter_name == "golden":
        filtered = ImageEnhance.Color(filtered).enhance(1.08)
        filtered = apply_warmth(filtered, 0.05)
    elif filter_name == "cold_light":
        filtered = ImageEnhance.Brightness(filtered).enhance(1.04)
        filtered = apply_warmth(filtered, -0.05)
    elif filter_name == "dramatic":
        filtered = ImageEnhance.Contrast(filtered).enhance(1.16)
        filtered = ImageEnhance.Color(filtered).enhance(0.90)
    elif filter_name == "calm":
        filtered = ImageEnhance.Contrast(filtered).enhance(0.94)
        filtered = ImageEnhance.Brightness(filtered).enhance(1.04)
    elif filter_name == "warm_contrast":
        filtered = ImageEnhance.Contrast(filtered).enhance(1.10)
        filtered = apply_warmth(filtered, 0.03)
    elif filter_name == "bright_cool":
        filtered = ImageEnhance.Brightness(filtered).enhance(1.08)
        filtered = ImageEnhance.Color(filtered).enhance(0.96)
    elif filter_name == "ray":
        filtered = ImageEnhance.Brightness(filtered).enhance(1.06)
        filtered = filtered.filter(ImageFilter.GaussianBlur(radius=0.4))
    elif filter_name == "perforation":
        filtered = ImageEnhance.Color(filtered).enhance(0.88)
        filtered = ImageEnhance.Contrast(filtered).enhance(1.06)
        arr = np.array(filtered, dtype=np.int16)
        noise = np.random.randint(-3, 4, size=arr.shape, dtype=np.int16)
        filtered = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8), mode="RGB")

    return Image.blend(img, filtered, intensity)


def apply_visual_uniqueness(img: Image.Image) -> Image.Image:
    """Полный визуальный проход: автоулучшение/наклон/ползунки/фильтр."""
    out = img.convert("RGB")

    # Автоматическое улучшение (как кнопка в редакторе) с шансом 40%
    if random.random() < 0.4:
        out = ImageOps.autocontrast(out, cutoff=random.randint(0, 1))

    # Небольшой наклон
    angle = random.uniform(0.3, 1.4) * random.choice([-1, 1])
    out = safe_rotate_and_crop(out, angle)

    # Ползунки настроек
    out = ImageEnhance.Brightness(out).enhance(1.0 + random.uniform(-0.04, 0.04))
    out = ImageEnhance.Contrast(out).enhance(1.0 + random.uniform(-0.05, 0.06))
    out = ImageEnhance.Color(out).enhance(1.0 + random.uniform(-0.04, 0.05))
    out = ImageEnhance.Sharpness(out).enhance(1.0 + random.uniform(-0.04, 0.07))
    out = adjust_shadows_highlights(out, random.uniform(-8.0, 8.0), random.uniform(-8.0, 8.0))
    out = apply_warmth(out, random.uniform(-0.025, 0.025))

    # Мягкая виньетка
    if random.random() < 0.5:
        out = apply_soft_vignette(out, random.randint(-10, 10))

    # Фильтр с умеренной интенсивностью
    filters = [
        "golden",
        "cold_light",
        "dramatic",
        "calm",
        "warm_contrast",
        "bright_cool",
        "ray",
        "perforation",
    ]
    out = apply_filter_preset(out, random.choice(filters), random.randint(25, 55))
    return out


# =====================================================================
# --- ЦИФРОВАЯ УНИКАЛИЗАЦИЯ ---
# =====================================================================
def apply_digital_uniqueness(img: Image.Image, variant_idx: int) -> bytes:
    """Меняет разрешение, пиксели, параметры JPEG и EXIF."""
    w, h = img.size
    dw = random.choice([-2, -1, 1, 2])
    dh = random.choice([-2, -1, 1, 2])
    resized = img.resize((max(16, w + dw), max(16, h + dh)), Image.Resampling.LANCZOS)

    mode_type = variant_idx % 4
    quality = random.randint(84, 94)
    subsampling = 0

    if mode_type == 0:
        arr = np.array(resized, dtype=np.int16)
        noise = np.random.randint(-3, 4, size=arr.shape, dtype=np.int16)
        resized = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8), mode="RGB")
        quality = random.randint(84, 90)
    elif mode_type == 1:
        arr = np.array(resized, dtype=np.int16)
        noise = np.random.randint(-2, 3, size=arr.shape, dtype=np.int16)
        resized = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8), mode="RGB")
        quality = random.randint(88, 93)
    elif mode_type == 2:
        resized = resized.convert("YCbCr").convert("RGB")
        quality = random.randint(90, 95)
    else:
        temp_buf = io.BytesIO()
        resized.save(temp_buf, format="JPEG", quality=89, subsampling=0)
        temp_buf.seek(0)
        resized = Image.open(temp_buf).convert("RGB")
        quality = random.randint(86, 92)

    exif_bytes = generate_random_exif()
    out_buf = io.BytesIO()
    save_kwargs = {
        "format": "JPEG",
        "quality": quality,
        "subsampling": subsampling,
        "optimize": True,
    }
    if exif_bytes:
        save_kwargs["exif"] = exif_bytes

    try:
        resized.save(out_buf, **save_kwargs)
    except Exception:
        save_kwargs.pop("exif", None)
        resized.save(out_buf, **save_kwargs)

    out_buf.seek(0)
    return out_buf.read()


# =====================================================================
# --- СБОРКА И ОТПРАВКА АРХИВА ---
# =====================================================================
async def run_uniqueness_job(raw_images: list[bytes], copies: int, chat_id: int, status_msg: Message):
    zip_buffer = io.BytesIO()
    used_names: set[str] = set()
    saved_count = 0
    archive_filename = f"{generate_random_id(7)}.zip"

    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for raw_bytes in raw_images:
            try:
                with Image.open(io.BytesIO(raw_bytes)) as opened:
                    base_img = ImageOps.exif_transpose(opened).convert("RGB")

                for _ in range(copies):
                    vis_img = apply_visual_uniqueness(base_img)
                    jpg_bytes = apply_digital_uniqueness(vis_img, saved_count)

                    file_id_name = generate_random_id(7)
                    while file_id_name in used_names:
                        file_id_name = generate_random_id(7)
                    used_names.add(file_id_name)

                    zf.writestr(f"{file_id_name}.jpg", jpg_bytes)
                    saved_count += 1
            except Exception as exc:
                print(f"Ошибка при обработке изображения: {exc}")

    zip_buffer.seek(0)
    if saved_count > 0:
        doc = BufferedInputFile(zip_buffer.read(), filename=archive_filename)
        await bot.send_document(
            chat_id=chat_id,
            document=doc,
            caption=f"✅ Готово! Копий: <b>{saved_count}</b>\nРандомные имена + визуал + новые метаданные.",
            parse_mode="HTML",
        )
        try:
            await status_msg.delete()
        except Exception:
            pass
    else:
        await status_msg.edit_text("⚠️ Не удалось обработать фото.")


async def download_messages_bytes(messages: list[Message]) -> list[bytes]:
    result: list[bytes] = []
    for msg in messages:
        if not msg.photo:
            continue
        photo = msg.photo[-1]
        tg_file = await bot.get_file(photo.file_id)
        downloaded = await bot.download_file(tg_file.file_path)
        raw = downloaded.read() if hasattr(downloaded, "read") else bytes(downloaded)
        result.append(raw)
    return result


async def finalize_album_collect(group_id: str, chat_id: int, prompt_msg: Message):
    await asyncio.sleep(1.8)
    messages = album_buffer.pop(group_id, None)
    if not messages:
        return

    caption_copies = extract_copies_from_text(messages[0].caption)
    if caption_copies is not None:
        await prompt_msg.edit_text(f"⚙️ Делаю <b>{caption_copies}</b> уникальных копий...", parse_mode="HTML")
        raw_images = await download_messages_bytes(messages)
        await run_uniqueness_job(raw_images, caption_copies, chat_id, prompt_msg)
    else:
        pending_jobs[chat_id] = {
            "messages": messages,
            "prompt_msg": prompt_msg,
        }
        await prompt_msg.edit_text(
            f"Сколько сделать копий для каждого фото? Введите число от <b>{MIN_COPIES}</b> до <b>{MAX_COPIES}</b> или выберите кнопку:",
            parse_mode="HTML",
            reply_markup=copies_keyboard(),
        )


# =====================================================================
# --- ХЕНДЛЕРЫ ---
# =====================================================================
@dp.message(Command("start"))
async def cmd_start(message: Message):
    await message.answer(
        "Привет! Кинь фото или альбом.\n"
        "Можно сразу указать число копий в подписи (например <code>10</code>) или ввести число после отправки.",
        parse_mode="HTML",
    )


@dp.message(F.photo)
async def on_photo(message: Message):
    chat_id = message.chat.id

    if not message.media_group_id:
        caption_copies = extract_copies_from_text(message.caption)
        if caption_copies is not None:
            status_msg = await message.reply(
                f"⚙️ Делаю <b>{caption_copies}</b> уникальных копий...",
                parse_mode="HTML",
            )
            raw_images = await download_messages_bytes([message])
            await run_uniqueness_job(raw_images, caption_copies, chat_id, status_msg)
            return

        prompt_msg = await message.reply(
            f"Сколько сделать копий? Введите число от <b>{MIN_COPIES}</b> до <b>{MAX_COPIES}</b> или нажмите кнопку:",
            parse_mode="HTML",
            reply_markup=copies_keyboard(),
        )
        pending_jobs[chat_id] = {
            "messages": [message],
            "prompt_msg": prompt_msg,
        }
        return

    group_id = message.media_group_id
    if group_id not in album_buffer:
        album_buffer[group_id] = []
        prompt_msg = await message.reply("⚙️ Собираю альбом...")
        asyncio.create_task(finalize_album_collect(group_id, chat_id, prompt_msg))
    album_buffer[group_id].append(message)


@dp.callback_query(F.data.startswith("copies:"))
async def on_copies_button(callback: CallbackQuery):
    chat_id = callback.message.chat.id if callback.message else callback.from_user.id
    job = pending_jobs.pop(chat_id, None)
    if not job:
        await callback.answer("Нет активного фото для обработки.", show_alert=True)
        return

    copies = int(callback.data.split(":", 1)[1])
    await callback.answer()
    status_msg = job["prompt_msg"]
    await status_msg.edit_text(f"⚙️ Делаю <b>{copies}</b> уникальных копий...", parse_mode="HTML")
    raw_images = await download_messages_bytes(job["messages"])
    await run_uniqueness_job(raw_images, copies, chat_id, status_msg)


@dp.message(F.text & ~F.text.startswith("/"))
async def on_copies_text(message: Message):
    chat_id = message.chat.id
    if chat_id not in pending_jobs:
        return

    copies = extract_copies_from_text(message.text)
    if copies is None:
        await message.reply(
            f"Введите число от <b>{MIN_COPIES}</b> до <b>{MAX_COPIES}</b>.",
            parse_mode="HTML",
        )
        return

    job = pending_jobs.pop(chat_id)
    status_msg = job["prompt_msg"]
    await status_msg.edit_text(f"⚙️ Делаю <b>{copies}</b> уникальных копий...", parse_mode="HTML")
    raw_images = await download_messages_bytes(job["messages"])
    await run_uniqueness_job(raw_images, copies, chat_id, status_msg)


async def main():
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
