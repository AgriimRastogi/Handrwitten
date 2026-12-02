import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

def make_comparison():
    # Load user Calligrapher.ai images
    user_img1_path = Path("C:/Users/basub/.gemini/antigravity/brain/e08723a9-0826-4402-9b7d-ced092d0eaf1/.user_uploaded/media_1794824595447_3a8fb649.png")
    user_img2_path = Path("C:/Users/basub/.gemini/antigravity/brain/e08723a9-0826-4402-9b7d-ced092d0eaf1/.user_uploaded/media_1794824599842_2a405a50.png")
    
    # Load our engine images
    our_img1_path = Path("outputs/web_test_hhhhh.png")
    our_img2_path = Path("outputs/web_test_slashes.png")
    
    # Create composite comparison
    # We will crop the canvas areas of both
    im_user_h = Image.open(user_img1_path).convert("RGB")
    im_user_s = Image.open(user_img2_path).convert("RGB")
    im_our_h = Image.open(our_img1_path).convert("RGB")
    im_our_s = Image.open(our_img2_path).convert("RGB")
    
    # Dimensions
    target_w = 1200
    row_h = 320
    header_h = 80
    total_h = header_h + row_h * 2 + 40
    
    comp = Image.new("RGB", (target_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(comp)
    
    try:
        font_title = ImageFont.truetype("arial.ttf", 24)
        font_sub = ImageFont.truetype("arial.ttf", 16)
        font_col = ImageFont.truetype("arial.ttf", 18)
    except:
        font_title = font_sub = font_col = ImageFont.load_default()
        
    # Title
    draw.text((30, 20), "Empirical Proof: Alex Graves Baseline vs. Our Governed Engine", fill=(17, 24, 39), font=font_title)
    draw.text((30, 52), "Testing real-world failure prompts in Calligrapher.ai (Graves 2013) vs. Our Synthesis System", fill=(100, 116, 139), font=font_sub)
    
    # Column headers
    draw.text((50, header_h + 10), "Calligrapher.ai (Alex Graves 2013 Baseline)", fill=(220, 38, 38), font=font_col)
    draw.text((650, header_h + 10), "Our Governed Synthesis Engine (Hybrid Frontier)", fill=(22, 163, 74), font=font_col)
    
    # Helper to crop canvas and fit into box (560, 260)
    def fit_crop(im, box_w=560, box_h=260):
        # crop center canvas
        w, h = im.size
        crop_box = (0, int(h * 0.12), w, int(h * 0.90))
        cropped = im.crop(crop_box)
        cropped.thumbnail((box_w, box_h), Image.Resampling.LANCZOS)
        # paste onto white pad
        pad = Image.new("RGB", (box_w, box_h), (255, 255, 255))
        px = (box_w - cropped.width) // 2
        py = (box_h - cropped.height) // 2
        pad.paste(cropped, (px, py))
        return pad

    # Row 1: hello world HHHHHHHHH
    y1 = header_h + 40
    crop_uh = fit_crop(im_user_h)
    crop_oh = fit_crop(im_our_h)
    comp.paste(crop_uh, (40, y1))
    comp.paste(crop_oh, (600, y1))
    
    # Border around boxes
    draw.rectangle([40, y1, 40 + 560, y1 + 260], outline=(254, 202, 202), width=2)
    draw.rectangle([600, y1, 600 + 560, y1 + 260], outline=(187, 247, 208), width=2)
    draw.text((50, y1 + 235), "FAIL: Repetitive barcode attractor loop ('mmmm')", fill=(220, 38, 38), font=font_sub)
    draw.text((610, y1 + 235), "SOLVED: Dwell governor preserves discrete letterforms", fill=(22, 163, 74), font=font_sub)

    # Row 2: // // /
    y2 = y1 + 280
    crop_us = fit_crop(im_user_s)
    crop_os = fit_crop(im_our_s)
    comp.paste(crop_us, (40, y2))
    comp.paste(crop_os, (600, y2))
    draw.rectangle([40, y2, 40 + 560, y2 + 260], outline=(254, 202, 202), width=2)
    draw.rectangle([600, y2, 600 + 560, y2 + 260], outline=(187, 247, 208), width=2)
    draw.text((50, y2 + 235), "FAIL: OOD punctuation causes chaotic looping knot", fill=(220, 38, 38), font=font_sub)
    draw.text((610, y2 + 235), "SOLVED: Motor-primitive synthesis renders natural strokes", fill=(22, 163, 74), font=font_sub)
    
    out_path = Path("outputs/graves_vs_governed_comparison.png")
    comp.save(out_path, quality=95)
    print(f"Saved side-by-side comparison to {out_path}")

if __name__ == "__main__":
    make_comparison()
