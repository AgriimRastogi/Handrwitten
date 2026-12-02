import asyncio
import sys
from pathlib import Path
from playwright.async_api import async_playwright

async def render(svg_path: str, png_path: str):
    svg_content = Path(svg_path).read_text(encoding="utf-8")
    html = f"""<!DOCTYPE html>
<html>
<body style="margin:0; background:white; display:flex; justify-content:center; align-items:center; height:100vh;">
{svg_content}
</body>
</html>"""
    async with async_playwright() as p:
        b = await p.chromium.launch()
        page = await b.new_page(viewport={"width": 900, "height": 300})
        await page.set_content(html)
        await page.screenshot(path=png_path)
        await b.close()
    print(f"Rendered {svg_path} -> {png_path}")

if __name__ == "__main__":
    s_path = sys.argv[1] if len(sys.argv) > 1 else "outputs/transformer_helllo_world.svg"
    p_path = sys.argv[2] if len(sys.argv) > 2 else "outputs/transformer_helllo_world.png"
    asyncio.run(render(s_path, p_path))
