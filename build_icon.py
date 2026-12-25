from PIL import Image, ImageDraw, ImageFilter
from pathlib import Path

SIZE = 1024
image = Image.new("RGBA", (SIZE, SIZE), (5, 18, 39, 255))
draw = ImageDraw.Draw(image)

draw.rounded_rectangle((28, 28, 996, 996), radius=220, fill=(7, 24, 49, 255), outline=(28, 174, 242, 255), width=34)
draw.rounded_rectangle((65, 65, 959, 959), radius=190, outline=(20, 76, 124, 255), width=10)

glow = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
glow_draw = ImageDraw.Draw(glow)
glow_draw.ellipse((175, 160, 850, 835), fill=(0, 120, 255, 70))
image = Image.alpha_composite(image, glow.filter(ImageFilter.GaussianBlur(95)))
draw = ImageDraw.Draw(image)

bars = [100, 170, 250, 330, 250, 170, 110, 210, 300, 230, 140]
bar_width, gap = 30, 48
start = (SIZE - (len(bars) * (bar_width + gap) - gap)) // 2
for index, height in enumerate(bars):
    x = start + index * (bar_width + gap)
    green = int(185 + 55 * index / (len(bars) - 1))
    blue = int(255 - 130 * index / (len(bars) - 1))
    draw.rounded_rectangle((x, 480-height//2, x+bar_width, 480+height//2), radius=15, fill=(35, green, blue, 255))

draw.rounded_rectangle((438, 245, 586, 555), radius=74, fill=(226, 241, 250, 255), outline=(50, 186, 255, 255), width=16)
draw.rounded_rectangle((457, 276, 567, 435), radius=50, fill=(24, 61, 91, 255), outline=(135, 220, 255, 255), width=8)
for y in range(300, 415, 25):
    for x in range(478, 548, 23):
        draw.ellipse((x, y, x+8, y+8), fill=(190, 226, 245, 255))
draw.arc((395, 365, 629, 590), 0, 180, fill=(40, 204, 255, 255), width=22)
draw.line((512, 590, 512, 655), fill=(210, 235, 248, 255), width=24)
draw.rounded_rectangle((440, 645, 584, 682), radius=18, fill=(85, 210, 245, 255))

draw.line((675, 650, 820, 505), fill=(55, 230, 135, 255), width=42)
draw.polygon([(800, 475), (855, 450), (835, 515)], fill=(55, 230, 135, 255))
draw.line((660, 690, 720, 630), fill=(230, 246, 255, 255), width=24)
draw.polygon([(770, 285), (784, 326), (825, 340), (784, 354), (770, 395), (756, 354), (715, 340), (756, 326)], fill=(105, 245, 170, 255))

assets = Path("assets")
assets.mkdir(exist_ok=True)
image.save(assets / "andalus-icon.png")
image.save(assets / "andalus.ico", format="ICO", sizes=[(256,256),(128,128),(64,64),(48,48),(32,32),(16,16)])
