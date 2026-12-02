import asyncio
import os
import re
import json
import io
import zipfile
import random
import uuid
from pathlib import Path
from datetime import datetime, timedelta, timezone
from collections import Counter
from aiogram import Bot, Dispatcher, F
from aiogram.types import Message, ChatJoinRequest, ChatMemberUpdated, BufferedInputFile
from aiogram.filters import Command, ChatMemberUpdatedFilter, JOIN_TRANSITION
from aiogram.exceptions import TelegramRetryAfter
from aiohttp import web

from PIL import Image, ImageEnhance, ImageFilter, ImageDraw, ImageOps
import piexif
import numpy as np

# --- НАСТРОЙКИ ---
TOKEN = os.getenv("BOT_TOKEN")
PORT = int(os.getenv("PORT", 8080))
SOURCE_CHANNEL_ID = -1004306238403
STORAGE_CHANNEL_ID = -1003721670958

bot = Bot(token=TOKEN)
dp = Dispatcher()
data_dir = Path("/app/data")
data_dir.mkdir(parents=True, exist_ok=True)

STATS_FILE = data_dir / "stats.json"
LINKS_FILE = data_dir / "links.json"
MESSAGES_FILE = data_dir / "messages.json"
REQUESTS_LOG_FILE = data_dir / "requests_log.json"

album_buffer = {}

# =====================================================================
# --- ГЕНЕРАЦИЯ СЛУЧАЙНЫХ МЕТАДАННЫХ ---
# =====================================================================
def generate_random_exif():
    """Создает абсолютно случайный EXIF-словарь"""
    makes_models = [
        (b"Apple", b"iPhone 14 Pro"), (b"Apple", b"iPhone 15"),
        (b"Samsung", b"Galaxy S23 Ultra"), (b"Samsung", b"Galaxy S24"),
        (b"Xiaomi", b"Xiaomi 13 Pro"), (b"Xiaomi", b"Redmi Note 12"),
        (b"Google", b"Pixel 8 Pro"), (b"Huawei", b"P60 Pro"),
        (b"Canon", b"EOS R5"), (b"Nikon", b"Z9"), (b"Sony", b"A7R V")
    ]
    make, model = random.choice(makes_models)

    days_ago = random.randint(0, 365 * 5)
    random_date = datetime.now() - timedelta(days=days_ago)
    date_str = random_date.strftime("%Y:%m:%d %H:%M:%S").encode()

    lat = random.uniform(-60.0, 70.0)
    lon = random.uniform(-170.0, 170.0)

    def to_dms(deg):
        d = int(abs(deg))
        m = int((abs(deg) - d) * 60)
        s = (abs(deg) - d - m / 60) * 3600
        return ((d, 1), (m, 1), (max(0, int(s * 100)), 100))

    lat_ref = b"N" if lat >= 0 else b"S"
    lon_ref = b"E" if lon >= 0 else b"W"

    exif_dict = {
        "0th": {
            piexif.ImageIFD.Make: make,
            piexif.ImageIFD.Model: model,
            piexif.ImageIFD.Software: random.choice([b"Adobe Photoshop 24.0", b"Lightroom 12.0", b"Snapseed", b"VSCO", b"Instagram"]),
            piexif.ImageIFD.DateTime: date_str,
            piexif.ImageIFD.ImageDescription: str(uuid.uuid4()).encode(),
        },
        "Exif": {
            piexif.ExifIFD.DateTimeOriginal: date_str,
            piexif.ExifIFD.DateTimeDigitized: date_str,
            piexif.ExifIFD.ExposureTime: (1, random.randint(60, 1000)),
            piexif.ExifIFD.FNumber: (random.randint(14, 28), 10),
            piexif.ExifIFD.ISOSpeedRatings: random.choice([100, 200, 400, 800, 1600]),
            piexif.ExifIFD.FocalLength: (random.randint(24, 85), 1),
        },
        "GPS": {
            piexif.GPSIFD.GPSLatitudeRef: lat_ref,
            piexif.GPSIFD.GPSLatitude: to_dms(lat),
            piexif.GPSIFD.GPSLongitudeRef: lon_ref,
            piexif.GPSIFD.GPSLongitude: to_dms(lon),
        },
    }
    try:
        return piexif.dump(exif_dict)
    except Exception:
        exif_dict.pop("GPS", None)
        return piexif.dump(exif_dict)

# =====================================================================
# --- ВИЗУАЛЬНАЯ УНИКАЛИЗАЦИЯ (ВИДИМАЯ РАЗНИЦА) ---
# =====================================================================
def adjust_shadows_highlights(img, shadows_val, highlights_val):
    if shadows_val == 0 and highlights_val == 0:
        return img
    img_array = np.array(img).astype(np.float32) / 255.0
    lum = 0.299 * img_array[:, :, 0] + 0.587 * img_array[:, :, 1] + 0.114 * img_array[:, :, 2]
    shadow_mask = np.clip(1.0 - lum * 2, 0, 1)[:, :, np.newaxis]
    highlight_mask = np.clip(lum * 2 - 1, 0, 1)[:, :, np.newaxis]
    img_array = img_array + (shadows_val / 100.0 * shadow_mask) + (highlights_val / 100.0 * highlight_mask)
    return Image.fromarray(np.clip(img_array * 255.0, 0, 255).astype(np.uint8))

def apply_vignette(img, strength):
    if strength == 0:
        return img
    width, height = img.size
    mask = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(mask)
    margin = min(width, height) // 3
    draw.ellipse((-margin, -margin, width + margin, height + margin), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=min(width, height) // 10))
    if strength > 0:
        black = Image.new('RGB', (width, height), (0, 0, 0))
        mask = mask.point(lambda p: 255 - p)
        img = Image.composite(img, black, mask.point(lambda p: p * (strength / 100)))
    else:
        white = Image.new('RGB', (width, height), (255, 255, 255))
        mask = mask.point(lambda p: 255 - p)
        img = Image.composite(img, white, mask.point(lambda p: p * (abs(strength) / 100)))
    return img

def apply_win_filter(img, filter_name, intensity):
    filtered = img.copy()
    if filter_name == 'golden':
        filtered = ImageEnhance.Color(filtered).enhance(1.1)
        r, g, b = filtered.split()
        r = r.point(lambda x: min(255, int(x * 1.1)))
        b = b.point(lambda x: int(x * 0.9))
        filtered = Image.merge("RGB", (r, g, b))
    elif filter_name == 'cold_light':
        filtered = ImageEnhance.Brightness(filtered).enhance(1.05)
        r, g, b = filtered.split()
        b = b.point(lambda x: min(255, int(x * 1.15)))
        r = r.point(lambda x: int(x * 0.9))
        filtered = Image.merge("RGB", (r, g, b))
    elif filter_name == 'dramatic':
        filtered = ImageEnhance.Contrast(filtered).enhance(1.3)
        filtered = ImageEnhance.Color(filtered).enhance(0.85)
    elif filter_name == 'calm':
        filtered = ImageEnhance.Contrast(filtered).enhance(0.9)
        filtered = ImageEnhance.Brightness(filtered).enhance(1.05)
    elif filter_name == 'warm_contrast':
        filtered = ImageEnhance.Contrast(filtered).enhance(1.15)
        r, g, b = filtered.split()
        r = r.point(lambda x: min(255, int(x * 1.05)))
        filtered = Image.merge("RGB", (r, g, b))
    elif filter_name == 'bright_cool':
        filtered = ImageEnhance.Brightness(filtered).enhance(1.15)
        filtered = ImageEnhance.Color(filtered).enhance(0.95)
    elif filter_name == 'ray':
        filtered = ImageEnhance.Brightness(filtered).enhance(1.1)
        filtered = filtered.filter(ImageFilter.GaussianBlur(0.5))
    elif filter_name == 'perforation':
        filtered = ImageEnhance.Color(filtered).enhance(0.8)
        filtered = ImageEnhance.Contrast(filtered).enhance(1.1)
        noise = np.random.randint(-5, 5, np.array(filtered).shape, dtype='int16')
        filtered = Image.fromarray(np.clip(np.array(filtered) + noise, 0, 255).astype('uint8'))
    return Image.blend(img, filtered, intensity / 100.0)

def apply_visual_uniqueness(img):
    if random.random() > 0.3:
        img = ImageOps.autocontrast(img, cutoff=random.randint(1, 3))
    img = img.rotate(random.uniform(0.3, 2.7) * random.choice([-1, 1]), resample=Image.BICUBIC, expand=False)
    img = ImageEnhance.Brightness(img).enhance(1.0 + (random.uniform(-8, 8) / 100))
    img = ImageEnhance.Contrast(img).enhance(1.0 + (random.uniform(-10, 10) / 100))
    img = ImageEnhance.Color(img).enhance(1.0 + (random.uniform(-8, 10) / 100))
    img = ImageEnhance.Sharpness(img).enhance(1.0 + (random.uniform(-8, 8) / 100))
    img = adjust_shadows_highlights(img, random.uniform(-15, 15), random.uniform(-15, 15))
    warmth = random.uniform(-5, 5) / 100
    r, g, b = img.split()
    r = r.point(lambda x: min(255, int(x * (1 + warmth))))
    b = b.point(lambda x: min(255, int(x * (1 - warmth))))
    img = Image.merge("RGB", (r, g, b))
    img = apply_vignette(img, random.randint(-80, 80))
    filters_list = ['golden', 'cold_light', 'dramatic', 'calm', 'warm_contrast', 'bright_cool', 'ray', 'perforation']
    img = apply_win_filter(img, random.choice(filters_list), random.randint(30, 70))
    return img

# =====================================================================
# --- ЦИФРОВАЯ УНИКАЛИЗАЦИЯ (ЖЕСТКАЯ) ---
# =====================================================================
def apply_digital_uniqueness(img, preset):
    extra_bytes = b""
    quality = 90
    new_w = max(1, img.width + random.choice([-2, -1, 1, 2]))
    new_h = max(1, img.height + random.choice([-2, -1, 1, 2]))
    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    if preset == 'affku':
        img_array = np.array(img)
        noise = np.random.randint(-15, 15, img_array.shape, dtype='int16')
        img = Image.fromarray(np.clip(img_array + noise, 0, 255).astype('uint8'))
        quality = random.randint(75, 85)
        extra_bytes = os.urandom(512)
    elif preset == 'wizard':
        img_array = np.array(img)
        noise = np.random.randint(-5, 5, img_array.shape, dtype='int16')
        img = Image.fromarray(np.clip(img_array + noise, 0, 255).astype('uint8'))
        quality = random.randint(88, 92)
        extra_bytes = os.urandom(256)
    elif preset == 'clicklead':
        img = img.convert('YCbCr').convert('RGB')
        quality = random.randint(92, 96)
        extra_bytes = os.urandom(128)
    elif preset == 'custom':
        temp_io = io.BytesIO()
        img.save(temp_io, format='JPEG', quality=85)
        temp_io.seek(0)
        img = Image.open(temp_io).convert("RGB")
        quality = random.randint(85, 90)
        extra_bytes = os.urandom(1024)

    exif_bytes = generate_random_exif()
    img_byte_arr = io.BytesIO()
    try:
        img.save(img_byte_arr, format='JPEG', quality=quality, exif=exif_bytes)
    except Exception:
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='JPEG', quality=quality)
    img_byte_arr.seek(0)
    return img_byte_arr.read() + extra_bytes

# =====================================================================
# --- ОБРАБОТКА АЛЬБОМА ---
# =====================================================================
async def process_album(messages, base_name, chat_id, msg_to_edit):
    presets = ['affku', 'wizard', 'clicklead', 'custom']
    zip_buffer = io.BytesIO()
    count = 0
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for i, message in enumerate(messages):
            try:
                photo = message.photo[-1]
                file = await bot.get_file(photo.file_id)
                file_bytes = await bot.download_file(file.file_path)
                original_img = Image.open(io.BytesIO(file_bytes.read())).convert("RGB")

                img = apply_visual_uniqueness(original_img)
                final_bytes = apply_digital_uniqueness(img, presets[i % 4])

                safe_base = re.sub(r'[^\w\s\-]', '_', base_name).strip() or "Uniq"
                zip_file.writestr(f"{safe_base}_{i+1}.jpg", final_bytes)
                count += 1
            except Exception as e:
                print(f"Ошибка обработки фото: {e}")

    zip_buffer.seek(0)
    if count > 0:
        safe_zip_name = re.sub(r'[^\w\s\-]', '_', base_name).strip() or "Uniq"
        document = BufferedInputFile(zip_buffer.read(), filename=f"{safe_zip_name}.zip")
        await bot.send_document(
            chat_id=chat_id,
            document=document,
            caption=f"✅ Готово! {count} уникальных фото в архиве.\n(Визуал + Рандомные метаданные)"
        )
        await msg_to_edit.delete()
    else:
        await msg_to_edit.edit_text("⚠️ Не удалось обработать фото.")

async def finalize_album(group_id, chat_id, msg_to_edit):
    await asyncio.sleep(2)
    if group_id in album_buffer:
        messages = album_buffer[group_id]
        base_name = messages[0].caption or "Uniq"
        del album_buffer[group_id]
        await process_album(messages, base_name, chat_id, msg_to_edit)

@dp.message(F.photo)
async def handle_unique_photo(message: Message):
    if not message.media_group_id:
        caption = message.caption or "Photo"
        msg = await message.reply("⚙️ Уникализирую (Визуал + Рандомные метаданные)...")
        await process_album([message], caption, message.chat.id, msg)
        return
    group_id = message.media_group_id
    if group_id not in album_buffer:
        album_buffer[group_id] = []
        msg = await message.reply("⚙️ Собираю фото из альбома...")
        asyncio.create_task(finalize_album(group_id, message.chat.id, msg))
    album_buffer[group_id].append(message)

# =====================================================================
# --- ОСТАЛЬНОЙ КОД (СТАТИСТИКА, ССЫЛКИ) ---
# =====================================================================
def load_stats():
    if STATS_FILE.exists():
        with open(STATS_FILE, "r", encoding="utf-8") as f:
            stats = json.load(f)
            for link, data in stats.items():
                if isinstance(data.get("requests"), int):
                    data["requests"] = [f"old_{i}" for i in range(data["requests"])]
                if isinstance(data.get("joins"), int):
                    data["joins"] = [f"old_{i}" for i in range(data["joins"])]
            return stats
    return {}

def save_stats(stats):
    with open(STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

def load_links():
    if LINKS_FILE.exists():
        with open(LINKS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_links(links):
    with open(LINKS_FILE, "w", encoding="utf-8") as f:
        json.dump(links, f, ensure_ascii=False, indent=2)

def load_messages():
    if MESSAGES_FILE.exists():
        with open(MESSAGES_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_messages(messages):
    with open(MESSAGES_FILE, "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False, indent=2)

def get_cycles():
    if not REQUESTS_LOG_FILE.exists():
        return {}
    with open(REQUESTS_LOG_FILE, "r", encoding="utf-8") as f:
        log_data = json.load(f)
    cycles = {}
    for entry in log_data:
        uid = entry.get("user_id", str(entry["timestamp"]))
        dt_utc = datetime.fromtimestamp(entry["timestamp"], timezone.utc)
        dt_kyiv = dt_utc + timedelta(hours=3)
        if dt_kyiv.hour < 7:
            dt_kyiv -= timedelta(days=1)
        cycle_key = dt_kyiv.strftime("%Y-%m-%d")
        if cycle_key not in cycles:
            cycles[cycle_key] = set()
        cycles[cycle_key].add((uid, entry["link"]))
    return cycles

@dp.chat_join_request()
async def handle_join_request(update: ChatJoinRequest):
    if update.chat.id != SOURCE_CHANNEL_ID:
        return
    link_name = update.invite_link.name if update.invite_link else "Unknown"
    user_id = update.from_user.id
    stats = load_stats()
    if link_name not in stats:
        stats[link_name] = {"requests": [], "joins": []}
    if user_id not in stats[link_name]["requests"]:
        stats[link_name]["requests"].append(user_id)
        save_stats(stats)
        log_data = []
        if REQUESTS_LOG_FILE.exists():
            with open(REQUESTS_LOG_FILE, "r", encoding="utf-8") as f:
                log_data = json.load(f)
        log_data.append({
            "link": link_name,
            "user_id": user_id,
            "timestamp": int(datetime.now(timezone.utc).timestamp())
        })
        if len(log_data) > 10000:
            log_data = log_data[-10000:]
        with open(REQUESTS_LOG_FILE, "w", encoding="utf-8") as f:
            json.dump(log_data, f)

@dp.chat_member(ChatMemberUpdatedFilter(JOIN_TRANSITION))
async def handle_user_join(update: ChatMemberUpdated):
    if update.chat.id != SOURCE_CHANNEL_ID:
        return
    link_name = update.invite_link.name if update.invite_link else "Unknown"
    user_id = update.new_chat_member.user.id
    stats = load_stats()
    if link_name not in stats:
        stats[link_name] = {"requests": [], "joins": []}
    if user_id not in stats[link_name]["joins"]:
        stats[link_name]["joins"].append(user_id)
        save_stats(stats)

@dp.message(Command("report"))
async def cmd_report(message: Message):
    cycles = get_cycles()
    if not cycles:
        return await message.answer("Данных пока нет.")
    report_text = "📊 <b>Отчет по заявкам (с 07:00 до 07:00):</b>\n\n"
    for cycle_key in sorted(cycles.keys(), reverse=True)[:7]:
        date_obj = datetime.strptime(cycle_key, "%Y-%m-%d")
        next_date = date_obj + timedelta(days=1)
        period_str = f"{date_obj.strftime('%d.%m')} 07:00 — {next_date.strftime('%d.%m')} 07:00"
        report_text += f"За {period_str}: {len(cycles[cycle_key])} заявок\n"
    all_unique = set()
    for users in cycles.values():
        all_unique.update(users)
    report_text += f"\n📈 <b>Всего за все время (уникальных):</b> {len(all_unique)} заявок"
    stats = load_stats()
    old_base = sum(
        len([x for x in d.get("requests", []) if isinstance(x, str) and x.startswith("old_")])
        for d in stats.values()
    )
    if old_base > 0:
        report_text += f"\n\n📦 <i>(Включая старую базу: {old_base} заявок)</i>"
    await message.answer(report_text, parse_mode="HTML")

async def handle_get_stats(request):
    stats, links = load_stats(), load_links()
    result = []
    for name, url in links.items():
        reqs = len(stats.get(name, {}).get("requests", []))
        joins = len(stats.get(name, {}).get("joins", []))
        result.append({"name": name, "requests": reqs, "joins": joins, "url": url})
    for name, v in stats.items():
        if name not in links:
            result.append({
                "name": name,
                "requests": len(v.get("requests", [])),
                "joins": len(v.get("joins", [])),
                "url": ""
            })
    return web.json_response(result, headers={"Access-Control-Allow-Origin": "*"})

async def handle_get_dashboard(request):
    stats = load_stats()
    total = sum(len(v.get("requests", [])) for v in stats.values())
    cycles = get_cycles()
    now_kyiv = datetime.now(timezone.utc) + timedelta(hours=3)
    if now_kyiv.hour < 7:
        current_date = (now_kyiv - timedelta(days=1)).strftime("%Y-%m-%d")
        yesterday_date = (now_kyiv - timedelta(days=2)).strftime("%Y-%m-%d")
    else:
        current_date = now_kyiv.strftime("%Y-%m-%d")
        yesterday_date = (now_kyiv - timedelta(days=1)).strftime("%Y-%m-%d")
    today = len(cycles.get(current_date, set()))
    yesterday = len(cycles.get(yesterday_date, set()))
    return web.json_response(
        {"total_requests": total, "today_requests": today, "yesterday_requests": yesterday},
        headers={"Access-Control-Allow-Origin": "*"}
    )

async def handle_get_daily_report(request):
    report = {"history": []}
    cycles = get_cycles()
    if not cycles:
        return web.json_response(report, headers={"Access-Control-Allow-Origin": "*"})
    now_kyiv = datetime.now(timezone.utc) + timedelta(hours=3)
    if now_kyiv.hour < 7:
        current_cycle_date = (now_kyiv - timedelta(days=1)).replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    else:
        current_cycle_date = now_kyiv.replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    earliest_date = datetime.strptime(min(cycles.keys()), "%Y-%m-%d") if cycles else current_cycle_date
    temp_date = current_cycle_date
    while temp_date >= earliest_date:
        cycle_key = temp_date.strftime("%Y-%m-%d")
        start_date = temp_date
        end_date = start_date + timedelta(days=1)
        period_str = f"{start_date.strftime('%d.%m')} 07:00 — {end_date.strftime('%d.%m')} 07:00"
        cycle_users = cycles.get(cycle_key, set())
        link_counts = Counter()
        for u_id, l_name in cycle_users:
            link_counts[l_name] += 1
        details = [{"link": k, "count": v} for k, v in link_counts.most_common()]
        report["history"].append({"period": period_str, "total": len(cycle_users), "details": details})
        temp_date -= timedelta(days=1)
    return web.json_response(report, headers={"Access-Control-Allow-Origin": "*"})

async def handle_create_single(request):
    headers = {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type"
    }
    if request.method == 'OPTIONS':
        return web.Response(status=200, headers=headers)
    try:
        data = await request.json()
        channel_name, index, count = data.get("name"), data.get("index"), data.get("count", 1)
        link_name = f"{index}_{channel_name}"
        links, msgs = load_links(), load_messages()
        retry = True
        url = None
        while retry:
            try:
                link = await bot.create_chat_invite_link(
                    chat_id=SOURCE_CHANNEL_ID,
                    name=link_name,
                    creates_join_request=True
                )
                url = link.invite_link
                links[link_name] = url
                await asyncio.sleep(2.0)
                retry = False
            except TelegramRetryAfter as e:
                await asyncio.sleep(e.retry_after + 2)
            except Exception as e:
                return web.json_response({"status": "error", "message": str(e)}, status=500, headers=headers)
        save_links(links)
        if index == count:
            c_links = [links[f"{i}_{channel_name}"] for i in range(1, count + 1) if f"{i}_{channel_name}" in links]
            if c_links:
                try:
                    safe_title = re.sub(r'([_*\[\]()~`>#+\-=|{}.!])', r'\\\1', channel_name)
                    sent = await bot.send_message(
                        STORAGE_CHANNEL_ID,
                        f"📁 **{safe_title}**\n```\n{chr(10).join(c_links)}\n```",
                        parse_mode="MarkdownV2"
                    )
                    msgs[channel_name] = sent.message_id
                    save_messages(msgs)
                except Exception:
                    pass
        return web.json_response({"status": "ok", "link": url}, headers=headers)
    except Exception as e:
        return web.json_response({"status": "error", "message": str(e)}, status=500, headers=headers)

async def handle_delete_links(request):
    headers = {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type"
    }
    if request.method == 'OPTIONS':
        return web.Response(status=200, headers=headers)
    try:
        data = await request.json()
        names = data.get("names", [])
        stats, links, msgs = load_stats(), load_links(), load_messages()
        count = 0
        del_channels = set()
        for name in names:
            if name in links:
                try:
                    await bot.revoke_chat_invite_link(chat_id=SOURCE_CHANNEL_ID, invite_link=links[name])
                except Exception:
                    pass
                del links[name]
            if name in stats:
                del stats[name]
                count += 1
            parts = name.split("_", 1)
            if len(parts) == 2:
                del_channels.add(parts[1])
        for ch in del_channels:
            if ch in msgs:
                try:
                    await bot.delete_message(chat_id=STORAGE_CHANNEL_ID, message_id=msgs[ch])
                except Exception:
                    pass
                del msgs[ch]
        save_stats(stats)
        save_links(links)
        save_messages(msgs)
        return web.json_response({"status": "ok", "deleted": count}, headers=headers)
    except Exception as e:
        return web.json_response({"status": "error", "message": str(e)}, status=500, headers=headers)

@dp.message(Command("delete"))
async def cmd_delete(message: Message):
    args = message.text.replace("/delete", "").strip()
    if not args:
        return
    names = args.split()
    stats, links, msgs = load_stats(), load_links(), load_messages()
    count = 0
    del_channels = set()
    for name in names:
        if name in links:
            try:
                await bot.revoke_chat_invite_link(chat_id=SOURCE_CHANNEL_ID, invite_link=links[name])
            except Exception:
                pass
            del links[name]
        if name in stats:
            del stats[name]
            count += 1
        parts = name.split("_", 1)
        if len(parts) == 2:
            del_channels.add(parts[1])
    for ch in del_channels:
        if ch in msgs:
            try:
                await bot.delete_message(chat_id=STORAGE_CHANNEL_ID, message_id=msgs[ch])
            except Exception:
                pass
            del msgs[ch]
    save_stats(stats)
    save_links(links)
    save_messages(msgs)
    await message.answer(f"✅ Удалено: {count}")

@dp.message(Command("start"))
async def cmd_start(message: Message):
    await message.answer("Привет! Открой Mini App или кинь фото/альбом с подписью 'Название'", parse_mode="HTML")

@dp.message(F.text & ~F.text.startswith("/"))
async def handle_text_list(message: Message):
    args = message.text.strip()
    if not args:
        return
    lines = [line.strip() for line in args.split("\n") if line.strip()]
    tasks, total_links = [], 0
    for line in lines:
        try:
            if "|" in line:
                p = line.rsplit("|", 1)
                name, count = p[0].strip(), int(p[1].strip())
            else:
                m = re.search(r'(\d+)$', line)
                if not m:
                    continue
                name, count = line[:m.start()].strip(), int(m.group(1))
            if count > 0 and name:
                tasks.append({"name": name, "target": count, "current": 0})
                total_links += count
        except Exception:
            pass
    if total_links == 0:
        return

    def build_text():
        done = sum(t["current"] for t in tasks)
        pct = int((done / total_links) * 100)
        bar = "▰" * int(pct / 10) + "▱" * (10 - int(pct / 10))
        t_text = "".join([
            f"{'✅' if t['current']==t['target'] else ('⏳' if t['current']>0 else '⏸')} {t['name']}: <code>{t['current']}/{t['target']}</code>\n"
            for t in tasks
        ])
        return f"🚀 <b>Генерация</b>\n<code>[{bar}]</code> <b>{pct}%</b>\nГотово: <b>{done} из {total_links}</b>\n\n{t_text}"

    try:
        await message.delete()
    except Exception:
        pass
    msg = await message.answer(build_text(), parse_mode="HTML")
    created, links, msgs = 0, load_links(), load_messages()
    for task in tasks:
        clean_name = task["name"]
        c_links = []
        for i in range(1, task["target"] + 1):
            link_name = f"{i}_{clean_name}"
            while True:
                try:
                    link = await bot.create_chat_invite_link(
                        chat_id=SOURCE_CHANNEL_ID,
                        name=link_name,
                        creates_join_request=True
                    )
                    c_links.append(link.invite_link)
                    links[link_name] = link.invite_link
                    task["current"] += 1
                    created += 1
                    break
                except TelegramRetryAfter as e:
                    try:
                        await msg.edit_text(build_text() + f"\n⏳ Ждем {e.retry_after}...", parse_mode="HTML")
                    except Exception:
                        pass
                    await asyncio.sleep(e.retry_after + 2)
                except Exception:
                    break
            try:
                await msg.edit_text(build_text(), parse_mode="HTML")
            except Exception:
                pass
            await asyncio.sleep(2.0)
        if c_links:
            try:
                safe_title = re.sub(r'([_*\[\]()~`>#+\-=|{}.!])', r'\\\1', task['name'])
                sent = await bot.send_message(
                    STORAGE_CHANNEL_ID,
                    f"📁 **{safe_title}**\n```\n{chr(10).join(c_links)}\n```",
                    parse_mode="MarkdownV2"
                )
                msgs[task["name"]] = sent.message_id
            except Exception:
                pass
    save_links(links)
    save_messages(msgs)
    await msg.edit_text(f"🎉 Готово! {created} ссылок.", parse_mode="HTML")

async def main():
    app = web.Application()
    app.router.add_get('/api/stats', handle_get_stats)
    app.router.add_get('/api/dashboard', handle_get_dashboard)
    app.router.add_get('/api/daily_report', handle_get_daily_report)
    app.router.add_post('/api/create_single', handle_create_single)
    app.router.add_options('/api/create_single', handle_create_single)
    app.router.add_post('/api/delete', handle_delete_links)
    app.router.add_options('/api/delete', handle_delete_links)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, '0.0.0.0', PORT)
    await site.start()
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())
