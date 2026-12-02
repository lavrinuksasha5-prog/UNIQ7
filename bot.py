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
from aiogram.types import BufferedInputFile, Message
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

# --- НАСТРОЙКИ ---
TOKEN = os.getenv("BOT_TOKEN")
MAX_COPIES_PER_PHOTO = 50  # Защита от случайного огромного числа в подписи

bot = Bot(token=TOKEN)
dp = Dispatcher()

album_buffer = {}


# =====================================================================
# --- РАНДОМНЫЕ НАЗВАНИЯ ФАЙЛОВ И АРХИВА ---
# =====================================================================
def generate_random_name(length: int | None = None) -> str:
    """Генерирует полностью случайное имя файла/архива."""
    prefixes = [
        "img", "pic", "shot", "frame", "snap", "raw", "media", "asset",
        "file", "item", "unit", "pack", "drop", "set", "v", "id"
    ]
    chars = "abcdefghijklmnopqrstuvwxyz0123456789"
    rand_len = length if length is not None else random.randint(7, 13)
    body = "".join(random.choices(chars, k=rand_len))
    if random.random() < 0.65:
        prefix = random.choice(prefixes)
        sep = random.choice(["_", "-", ""])
        return f"{prefix}{sep}{body}"
    return body


def parse_copies_from_caption(raw_caption: str | None) -> int:
    """Достаёт количество копий из подписи (например 'Н 10' -> 10), иначе 1."""
    text = (raw_caption or "").strip()
    if not text:
        return 1

    import re
    match = re.search(r"(\d+)\s*$", text)
    if match:
        copies_num = int(match.group(1))
        if copies_num >= 1:
            return min(copies_num, MAX_COPIES_PER_PHOTO)
    return 1


# =====================================================================
# --- ГЕНЕРАЦИЯ СЛУЧАЙНЫХ МЕТАДАННЫХ ---
# =====================================================================
def _to_exif_rational(value: float, scale: int = 100):
    val = max(0, int(round(abs(value) * scale)))
    return (val, scale)


def _deg_to_dms(deg: float):
    deg_abs = abs(deg)
    d = int(deg_abs)
    m_float = (deg_abs - d) * 60.0
    m = int(m_float)
    s_float = (m_float - m) * 60.0
    s = max(0, min(5999, int(round(s_float * 100))))
    return ((d, 1), (m, 1), (s, 100))


def generate_random_exif() -> bytes:
    """Создает корректный случайный EXIF-блок с устройством, датой и GPS."""
    devices = [
        (b"Apple", b"iPhone 14 Pro", b"17.5"),
        (b"Apple", b"iPhone 15 Pro", b"17.6"),
        (b"Apple", b"iPhone 16", b"18.0"),
        (b"Samsung", b"Galaxy S23 Ultra", b"S918BXXU5CXE1"),
        (b"Samsung", b"Galaxy S24", b"S921BXXU2AXE1"),
        (b"Google", b"Pixel 8 Pro", b"AP2A.240905.003"),
        (b"Xiaomi", b"13 Pro", b"23021RAA2Y"),
    ]
    make, model, software = random.choice(devices)

    days_ago = random.randint(1, 365 * 2)
    seconds_offset = random.randint(0, 86399)
    random_date = datetime.now() - timedelta(days=days_ago, seconds=seconds_offset)
    date_str = random_date.strftime("%Y:%m:%d %H:%M:%S").encode("ascii")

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
            piexif.ImageIFD.ImageDescription: f"img-{uuid.uuid4().hex[:12]}".encode("ascii"),
        },
        "Exif": {
            piexif.ExifIFD.DateTimeOriginal: date_str,
            piexif.ExifIFD.DateTimeDigitized: date_str,
            piexif.ExifIFD.ExposureTime: (1, random.choice([125, 250, 500, 1000])),
            piexif.ExifIFD.FNumber: _to_exif_rational(random.choice([1.6, 1.8, 2.0, 2.2, 2.8]), 10),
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
# --- ВИЗУАЛЬНАЯ УНИКАЛИЗАЦИЯ ---
# =====================================================================
def safe_rotate_and_crop(img: Image.Image, angle_deg: float) -> Image.Image:
    """Поворачивает фото и обрезает внутренний прямоугольник без пустых/чёрных краёв."""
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

    cropped = rotated.crop((left, top, right, bottom))
    return cropped.resize((w, h), Image.Resampling.LANCZOS)


def adjust_shadows_highlights(img: Image.Image, shadows_val: float, highlights_val: float) -> Image.Image:
    if shadows_val == 0 and highlights_val == 0:
        return img
    img_array = np.array(img, dtype=np.float32) / 255.0
    lum = 0.299 * img_array[:, :, 0] + 0.587 * img_array[:, :, 1] + 0.114 * img_array[:, :, 2]
    shadow_mask = np.clip(1.0 - lum * 2.0, 0.0, 1.0)[:, :, np.newaxis]
    highlight_mask = np.clip(lum * 2.0 - 1.0, 0.0, 1.0)[:, :, np.newaxis]
    img_array = img_array + (shadows_val / 100.0 * shadow_mask) + (highlights_val / 100.0 * highlight_mask)
    return Image.fromarray(np.clip(img_array * 255.0, 0.0, 255.0).astype(np.uint8), mode="RGB")


def apply_soft_vignette(img: Image.Image, strength_pct: int) -> Image.Image:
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

    factor = min(0.15, abs(strength_pct) / 100.0)
    overlay_color = (0, 0, 0) if strength_pct > 0 else (255, 255, 255)
    overlay = Image.new("RGB", (w, h), overlay_color)
    alpha = edge_mask.point(lambda p: int(p * factor))
    return Image.composite(overlay, img, alpha)


def apply_subtle_color_shift(img: Image.Image, warmth_delta: float) -> Image.Image:
    if abs(warmth_delta) < 0.001:
        return img
    arr = np.array(img, dtype=np.float32)
    arr[:, :, 0] = np.clip(arr[:, :, 0] * (1.0 + warmth_delta), 0, 255)
    arr[:, :, 2] = np.clip(arr[:, :, 2] * (1.0 - warmth_delta), 0, 255)
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


def apply_visual_uniqueness(img: Image.Image) -> Image.Image:
    out = img.convert("RGB")

    # 1. Лёгкий микро-кроп с возвратом к исходному размеру
    w, h = out.size
    crop_pct = random.uniform(0.01, 0.025)
    dx = max(1, int(w * crop_pct))
    dy = max(1, int(h * crop_pct))
    if w - 2 * dx > 32 and h - 2 * dy > 32:
        out = out.crop((dx, dy, w - dx, h - dy)).resize((w, h), Image.Resampling.LANCZOS)

    # 2. Небольшой поворот с безопасным кропом краёв
    angle = random.uniform(0.4, 1.5) * random.choice([-1, 1])
    out = safe_rotate_and_crop(out, angle)

    # 3. Аккуратная коррекция яркости, контраста, цвета, резкости и светов/теней
    out = ImageEnhance.Brightness(out).enhance(1.0 + random.uniform(-0.05, 0.05))
    out = ImageEnhance.Contrast(out).enhance(1.0 + random.uniform(-0.06, 0.07))
    out = ImageEnhance.Color(out).enhance(1.0 + random.uniform(-0.05, 0.06))
    out = ImageEnhance.Sharpness(out).enhance(1.0 + random.uniform(-0.05, 0.08))
    out = adjust_shadows_highlights(out, random.uniform(-10.0, 10.0), random.uniform(-10.0, 10.0))
    out = apply_subtle_color_shift(out, random.uniform(-0.03, 0.03))

    # 4. Мягкая виньетка (опционально)
    if random.random() < 0.5:
        out = apply_soft_vignette(out, random.randint(-12, 12))

    return out


# =====================================================================
# --- ЦИФРОВАЯ УНИКАЛИЗАЦИЯ ---
# =====================================================================
def apply_digital_uniqueness(img: Image.Image, preset: str) -> bytes:
    w, h = img.size
    dw = random.choice([-2, -1, 1, 2])
    dh = random.choice([-2, -1, 1, 2])
    img = img.resize((max(16, w + dw), max(16, h + dh)), Image.Resampling.LANCZOS)

    quality = 90
    subsampling = 0

    if preset == "affku":
        arr = np.array(img, dtype=np.int16)
        noise = np.random.randint(-4, 5, size=arr.shape, dtype=np.int16)
        img = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8), mode="RGB")
        quality = random.randint(83, 89)
    elif preset == "wizard":
        arr = np.array(img, dtype=np.int16)
        noise = np.random.randint(-2, 3, size=arr.shape, dtype=np.int16)
        img = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8), mode="RGB")
        quality = random.randint(88, 93)
    elif preset == "clicklead":
        img = img.convert("YCbCr").convert("RGB")
        quality = random.randint(90, 95)
    elif preset == "custom":
        temp_io = io.BytesIO()
        img.save(temp_io, format="JPEG", quality=88, subsampling=0)
        temp_io.seek(0)
        img = Image.open(temp_io).convert("RGB")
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
        img.save(out_buf, **save_kwargs)
    except Exception:
        save_kwargs.pop("exif", None)
        img.save(out_buf, **save_kwargs)

    out_buf.seek(0)
    return out_buf.read()


# =====================================================================
# --- ОБРАБОТКА ФОТО И АЛЬБОМОВ ---
# =====================================================================
async def process_album(messages, copies_per_photo: int, chat_id: int, msg_to_edit: Message):
    presets = ["affku", "wizard", "clicklead", "custom"]
    zip_buffer = io.BytesIO()
    total_saved = 0
    used_names = set()
    archive_name = f"{generate_random_name(9)}.zip"

    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for message in messages:
            try:
                photo = message.photo[-1]
                file = await bot.get_file(photo.file_id)
                file_bytes = await bot.download_file(file.file_path)
                raw_bytes = file_bytes.read() if hasattr(file_bytes, "read") else bytes(file_bytes)

                with Image.open(io.BytesIO(raw_bytes)) as opened:
                    original_img = ImageOps.exif_transpose(opened).convert("RGB")

                for _ in range(copies_per_photo):
                    vis_img = apply_visual_uniqueness(original_img)
                    final_bytes = apply_digital_uniqueness(
                        vis_img,
                        presets[total_saved % len(presets)],
                    )

                    rand_file_name = generate_random_name()
                    while rand_file_name in used_names:
                        rand_file_name = generate_random_name()
                    used_names.add(rand_file_name)

                    zip_file.writestr(f"{rand_file_name}.jpg", final_bytes)
                    total_saved += 1
            except Exception as e:
                print(f"Ошибка обработки фото: {e}")

    zip_buffer.seek(0)
    if total_saved > 0:
        document = BufferedInputFile(zip_buffer.read(), filename=archive_name)
        await bot.send_document(
            chat_id=chat_id,
            document=document,
            caption=f"✅ Готово! {total_saved} уникальных фото в архиве.\n(Рандомные имена + Визуал + EXIF)",
        )
        try:
            await msg_to_edit.delete()
        except Exception:
            pass
    else:
        await msg_to_edit.edit_text("⚠️ Не удалось обработать фото.")


async def finalize_album(group_id, chat_id, msg_to_edit):
    await asyncio.sleep(2)
    if group_id in album_buffer:
        messages = album_buffer.pop(group_id)
        copies = parse_copies_from_caption(messages[0].caption)
        await process_album(messages, copies, chat_id, msg_to_edit)


@dp.message(Command("start"))
async def cmd_start(message: Message):
    await message.answer(
        "Привет! Кинь фото или альбом (можно указать число копий в подписи, например <code>10</code>) — верну архив с рандомными названиями и уникальными копиями.",
        parse_mode="HTML",
    )


@dp.message(F.photo)
async def handle_unique_photo(message: Message):
    if not message.media_group_id:
        copies = parse_copies_from_caption(message.caption)
        msg = await message.reply(f"⚙️ Уникализирую ({copies} шт.)...")
        await process_album([message], copies, message.chat.id, msg)
        return

    group_id = message.media_group_id
    if group_id not in album_buffer:
        album_buffer[group_id] = []
        msg = await message.reply("⚙️ Собираю фото из альбома...")
        asyncio.create_task(finalize_album(group_id, message.chat.id, msg))
    album_buffer[group_id].append(message)


async def main():
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
