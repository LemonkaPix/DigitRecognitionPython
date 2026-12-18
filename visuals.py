from PIL import Image
from IPython.display import HTML, Image as DisplayImage, display

animStartPoints = [
    [(27, 27), (0, 27)],
    [(27, 27)],
    [(0, 27)],
    [(27, 0), (27, 27)],
    [(0, 0), (0, 27)],
    [(27, 0)],
    [(0, 0)],
    [(0, 0), (27, 0)],
    [(0, 0), (27, 0), (27, 27), (0, 27)],
]


def showSampleDigits(trainData, scale=2):
    strip = Image.new("RGB", (10 * 28 * scale + 9 * 4, 28 * scale), (40, 40, 40))

    for digit in range(10):
        for label, pixels in trainData:
            if label == digit:
                img = Image.new("RGB", (28, 28))
                for y in range(28):
                    for x in range(28):
                        val = int(pixels[y * 28 + x] * 255)
                        img.putpixel((x, y), (val, val, val))
                img = img.resize((28 * scale, 28 * scale), Image.NEAREST)
                strip.paste(img, (digit * (28 * scale + 4), 0))
                break

    display(strip)


def showBinarizationCompare(trainData, toMap, scale=2):
    count = 10
    width = count * 28 * scale + (count - 1) * 4
    height = 2 * 28 * scale + 6
    compareImg = Image.new("RGB", (width, height), (40, 40, 40))

    for digit in range(count):
        for label, pixels in trainData:
            if label == digit:
                grayImg = Image.new("RGB", (28, 28))
                binImg = Image.new("RGB", (28, 28))
                grid = toMap(pixels)

                for y in range(28):
                    for x in range(28):
                        g = int(pixels[y * 28 + x] * 255)
                        grayImg.putpixel((x, y), (g, g, g))

                        b = 255 if grid[y][x] == 1 else 0
                        binImg.putpixel((x, y), (b, b, b))

                grayImg = grayImg.resize((28 * scale, 28 * scale), Image.NEAREST)
                binImg = binImg.resize((28 * scale, 28 * scale), Image.NEAREST)

                offsetX = digit * (28 * scale + 4)
                compareImg.paste(grayImg, (offsetX, 0))
                compareImg.paste(binImg, (offsetX, 28 * scale + 6))
                break

    display(compareImg)


def showWaterGif(pixels, toMap, directions, fileName, scale=2, stepsPerFrame=20):
    baseGrid = toMap(pixels)
    colors = {0: (0, 0, 0), 1: (255, 255, 255), 2: (220, 50, 50)}

    grids = []
    queues = []
    for i in range(9):
        g = [row[:] for row in baseGrid]
        q = []
        for sx, sy in animStartPoints[i]:
            if g[sy][sx] == 0:
                q.append((sx, sy))
                g[sy][sx] = 2
        grids.append(g)
        queues.append(q)

    frames = []
    width = 9 * 28 * scale + 8 * 4
    height = 28 * scale

    while True:
        frame = Image.new("RGB", (width, height), (40, 40, 40))
        for i in range(9):
            img = Image.new("RGB", (28, 28))
            for y in range(28):
                for x in range(28):
                    img.putpixel((x, y), colors[grids[i][y][x]])
            img = img.resize((28 * scale, 28 * scale), Image.NEAREST)
            frame.paste(img, (i * (28 * scale + 4), 0))
        frames.append(frame)

        anyActive = False
        for i in range(9):
            for _ in range(stepsPerFrame):
                if len(queues[i]) == 0:
                    break
                anyActive = True
                x, y = queues[i].pop(0)
                for dx, dy in directions[i]:
                    nx = x + dx
                    ny = y - dy
                    if nx < 0 or nx >= 28 or ny < 0 or ny >= 28:
                        continue
                    if grids[i][ny][nx] == 0:
                        queues[i].append((nx, ny))
                        grids[i][ny][nx] = 2

        if not anyActive:
            break

    for _ in range(10):
        frames.append(frames[-1])

    frames[0].save(fileName, save_all=True, append_images=frames[1:], duration=80, loop=0)
    display(DisplayImage(filename=fileName))


def showConfusionMatrix(confMatrix, k=1):
    html = f"<h4>Macierz pomyłek dla k-NN (k = {k}) w ℝ⁹</h4>"
    html += '<table style="border-collapse: collapse; text-align: center; font-family: sans-serif;">'
    html += '<thead><tr><th style="border: 1px solid #888; padding: 6px 10px;">Prawda \\ Predykcja</th>'

    for d in range(10):
        html += f'<th style="border: 1px solid #888; padding: 6px 10px;">{d}</th>'
    html += '<th style="border: 1px solid #888; padding: 6px 10px;">Skuteczność</th></tr></thead><tbody>'

    for digit in range(10):
        row = confMatrix[digit]
        total = sum(row)
        acc = (row[digit] / total * 100) if total > 0 else 0
        html += f'<tr><th style="border: 1px solid #888; padding: 6px 10px;">{digit}</th>'

        for pred in range(10):
            val = row[pred]
            if pred == digit and val > 0:
                bg = "background-color: rgba(46, 125, 50, 0.25); font-weight: bold;"
            elif val > 0:
                bg = "background-color: rgba(211, 47, 47, 0.18);"
            else:
                bg = "color: #888;"
            html += f'<td style="border: 1px solid #888; padding: 6px 10px; {bg}">{val}</td>'

        html += f'<td style="border: 1px solid #888; padding: 6px 10px; font-weight: bold;">{acc:.1f}%</td></tr>'

    html += "</tbody></table>"
    display(HTML(html))
