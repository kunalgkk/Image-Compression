# Image Compression using K-Means Clustering

An unsupervised machine learning project that compresses images by **colour quantization**. K-means groups similar pixel colours together and replaces every pixel with its cluster's representative colour (the centroid). The result is then saved as an optimized JPEG, giving file-size reductions of **up to 90%** with minimal perceptible quality loss.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-KMeans-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Table of contents

1. [Visual comparison](#visual-comparison)
2. [Size comparison](#size-comparison)
3. [How it works](#how-it-works)
4. [Pipeline](#pipeline)
5. [Project structure](#project-structure)
6. [Installation](#installation)
7. [Usage](#usage)
8. [Code walkthrough](#code-walkthrough)
9. [Choosing k and quality](#choosing-k-and-quality)
10. [Why K-means](#why-k-means)
11. [Limitations](#limitations)
12. [Future work](#future-work)
13. [Applications](#applications)
14. [Author](#author)

---

## Visual comparison

> Put your images in the `images/` folder using the names below, and these will display automatically on GitHub.

### Original vs compressed (side by side)

| Original | K = 4 colours | K = 16 colours | K = 64 colours |
|:426KB:|:435KB:|:379KB:|:279KB:|
| <img src="kmeans/Kunal Project exbhition km64.jpg" width="220"> | <img src="kmeans/Kunal Project exbhition km32.jpg" width="220"> | <img src="kmeans/Kunal Project exbhition km16.jpg" width="220"> | <img src="kmeans/Kunal Project exbhition km8.jpg" width="220"> |


### All compression levels

| K (colours) | Result | File size | Reduction |
| Original (1100) | Kunal Project Exhibition Picture | 427 KB | 0% |
| 8| Kunal Project Exhibition Picture km 8 | 426 KB | 0.23% |
| 16| Kunal Project Exhibition Picture km 16 | 435 KB | -1.87% |
| 32 | Kunal Project Exhibition Picture km 32 | 379 KB | 11.24% |
| 64 | Kunal Project Exhibition Picture km 64 | 279 KB | 34.66% |
### Zoomed-in detail

Zooming into a small region shows what is lost at each level (colour banding at low K).

| Original (zoom) | K = 8 (zoom) | K = 32 (zoom) |
|:---:|:---:|:---:|
| <img src="images/zoom_original.jpg" width="250"> | <img src="Kunal Project exbhition km8.jpg" width="250"> | <img src="Kunal Project exbhition km64.jpg" width="250"> |

### Colour palette found by K-means

The centroids are the final palette. Each pixel in the output uses one of these colours.

| K = 16 | K = 64 |
|:---:|:---:|
| <img src="images/palette_k4.png" width="250"> | <img src="Kunal Project exbhition km16.jpg" width="250"> | <img src="Kunal Project exbhition km64.jpg" width="250"> |

---

## Size comparison

Fill in your measured values (the helper script below can generate this table for you).

| K | JPEG quality | Size (KB) | Reduction | PSNR (dB) | SSIM |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Original | - | XXXX | 0% | - | 1.00 |
| 4 | 50 | XX | XX% | XX | XX |
| 8 | 50 | XX | XX% | XX | XX |
| 16 | 50 | XX | XX% | XX | XX |
| 32 | 50 | XX | XX% | XX | XX |
| 64 | 50 | XX | XX% | XX | XX |

Rule of thumb for the trade-off:

- Lower **K** means a smaller file but visible colour banding.
- Lower **JPEG quality** means a smaller file but blur and blocky artifacts.
- Reduction is calculated as `(original size - compressed size) / original size x 100`.

---

## How it works

An image is a grid of pixels, and each pixel is an `(R, G, B)` triple with values from 0 to 255. A typical photo can contain thousands of slightly different colours, but the human eye cannot tell many of them apart.

1. **Treat every pixel as a point** in 3D colour space.
2. **Run K-means** to find `k` centroids (representative colours):
   - Initialize `k` centroids (scikit-learn uses `k-means++`).
   - Assign each pixel to its nearest centroid (Euclidean distance).
   - Move each centroid to the mean of its assigned pixels.
   - Repeat until the centroids stop moving.
3. **Replace every pixel** with the colour of its centroid. The image now has only `k` distinct colours.
4. **Save as an optimized JPEG** with a chosen quality to shrink the file further.

---

## Pipeline

```mermaid
flowchart TD
    A[Input image JPG / PNG] --> B[Load and convert to RGB array<br/>shape H x W x 3]
    B --> C[Flatten to pixel list<br/>shape H*W x 3]
    C --> D[K-means clustering<br/>find k centroids and labels]
    D --> E[Replace each pixel with its centroid colour]
    E --> F[Reshape back to H x W x 3]
    F --> G[Save as optimized JPEG<br/>quality = 1 to 100]
    G --> H[Compressed image]
```

### Code architecture

```mermaid
flowchart LR
    subgraph Imports
        os
        numpy
        sklearn[sklearn.cluster.KMeans]
        PIL[PIL.Image]
    end
    subgraph kmeans_compress.py
        M[main block: input path, k, quality] --> L[load_image]
        L --> C[compress_image_kmeans]
        C --> S[save_compressed_image]
    end
    Imports --> kmeans_compress.py
```

---

## Project structure

```
image-compression-kmeans/
├── kmeans_compress.py      # main script
├── compare.py              # optional: builds the size / PSNR / SSIM table
├── requirements.txt
├── 
├── PSNR Calculator
├── README.md
└── images/
    ├── original.jpg
    ├── k2.jpg  k4.jpg  k8.jpg  k16.jpg  k32.jpg  k64.jpg
    ├── zoom_original.jpg  zoom_k8.jpg  zoom_k32.jpg
    └── palette_k4.png  palette_k16.png  palette_k64.png
```

---

## Installation

```bash
git clone https://github.com/<your-username>/image-compression-kmeans.git
cd image-compression-kmeans
pip install -r requirements.txt
```

`requirements.txt`

```
numpy
scikit-learn
pillow
```

Optional (only for `compare.py`):

```
scikit-image
```

### What each library is used for

| Library | Import | Purpose |
|---|---|---|
| `os` | `import os` | Build output file paths (standard library, nothing to install) |
| NumPy | `import numpy as np` | Fast numeric arrays, reshaping, indexing |
| scikit-learn | `from sklearn.cluster import KMeans` | K-means implementation |
| Pillow | `from PIL import Image` | Open, convert and save images |

---

## Usage

```bash
python kmeans_compress.py
```

You will be asked for three inputs:

```
Enter the path to the input image: photo.png
Enter the number of colors to compress the image to: 16
Enter the JPEG quality for saving (1-100, lower is more compressed): 50
```

Output: `photo_kmeans_16_colors_optimized.jpg`, saved next to the original.

---

## Code walkthrough

```python
import os
import numpy as np
from sklearn.cluster import KMeans
from PIL import Image


def load_image(filepath):
    """Load an image and convert it to a NumPy array."""
    img = Image.open(filepath).convert('RGB')   # force 3 channels
    return np.array(img)                        # shape (H, W, 3)


def compress_image_kmeans(image, n_colors):
    """Reduce the image to n_colors using K-means."""
    h, w, c = image.shape
    pixels = image.reshape(-1, c)               # (H*W, 3)

    kmeans = KMeans(n_clusters=n_colors, random_state=42)
    kmeans.fit(pixels)                          # learn the palette

    # replace every pixel with its cluster centre
    compressed_pixels = kmeans.cluster_centers_[kmeans.labels_].astype(np.uint8)
    return compressed_pixels.reshape(h, w, c)


def save_compressed_image(image, input_path, n_colors, quality=50):
    """Save with optimized JPEG settings."""
    directory = os.path.dirname(input_path)
    base = os.path.splitext(os.path.basename(input_path))[0]
    output_path = os.path.join(directory, f"{base}_kmeans_{n_colors}_colors_optimized.jpg")

    Image.fromarray(image).save(output_path, format='JPEG',
                                quality=quality, optimize=True)
    print(f"Compressed image saved as: {output_path}")


if __name__ == "__main__":
    input_filepath = input("Enter the path to the input image: ")
    n_colors = int(input("Enter the number of colors to compress the image to: "))
    quality = int(input("Enter the JPEG quality for saving (1-100, lower is more compressed): "))

    original_image = load_image(input_filepath)
    compressed_image = compress_image_kmeans(original_image, n_colors)
    save_compressed_image(compressed_image, input_filepath, n_colors, quality)
```

### Key lines explained

| Line | Meaning |
|---|---|
| `.convert('RGB')` | Guarantees 3 channels (handles PNG transparency and grayscale) |
| `image.reshape(-1, c)` | Flattens the grid into a list of pixels; `-1` means "infer this size" |
| `KMeans(n_clusters=k)` | `k` is the number of colours in the final palette |
| `random_state=42` | Fixed seed so results are reproducible |
| `kmeans.labels_` | Cluster number of every pixel |
| `kmeans.cluster_centers_` | The `k` palette colours |
| `.astype(np.uint8)` | Centroids are decimals; images need integers from 0 to 255 |
| `optimize=True` | Extra encoder pass for a smaller file at no quality cost |

---

## Choosing k and quality

| Goal | Suggested K | Suggested quality |
|---|:---:|:---:|
| Maximum compression (icons, posters) | 4 - 8 | 30 - 50 |
| Balanced (web images) | 16 - 32 | 50 - 70 |
| High quality (photos) | 64 - 128 | 75 - 90 |

---

## Helper script: generate the comparison table

Save as `compare.py` to measure size, reduction, PSNR and SSIM for every output image.

```python
import os
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

original_path = "images/original.jpg"
outputs = {2: "images/k2.jpg", 4: "images/k4.jpg", 8: "images/k8.jpg",
           16: "images/k16.jpg", 32: "images/k32.jpg", 64: "images/k64.jpg"}

orig = np.array(Image.open(original_path).convert("RGB"))
orig_kb = os.path.getsize(original_path) / 1024

print("| K | Size (KB) | Reduction | PSNR (dB) | SSIM |")
print("|:-:|:-:|:-:|:-:|:-:|")
print(f"| Original | {orig_kb:.0f} | 0% | - | 1.00 |")

for k, path in outputs.items():
    comp = np.array(Image.open(path).convert("RGB"))
    kb = os.path.getsize(path) / 1024
    red = (orig_kb - kb) / orig_kb * 100
    p = psnr(orig, comp, data_range=255)
    s = ssim(orig, comp, channel_axis=2, data_range=255)
    print(f"| {k} | {kb:.0f} | {red:.1f}% | {p:.2f} | {s:.3f} |")
```

Copy the printed rows into the table in [Size comparison](#size-comparison).

### Make a side-by-side comparison image

```python
from PIL import Image

names = ["original", "k4", "k16", "k64"]
imgs = [Image.open(f"images/{n}.jpg").resize((400, 300)) for n in names]

sheet = Image.new("RGB", (400 * len(imgs), 300), "white")
for i, im in enumerate(imgs):
    sheet.paste(im, (i * 400, 0))
sheet.save("images/comparison_strip.jpg")
```

### Save the colour palette as an image

```python
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans

img = np.array(Image.open("images/original.jpg").convert("RGB"))
pixels = img.reshape(-1, 3)
k = 16
centers = KMeans(n_clusters=k, random_state=42).fit(pixels).cluster_centers_.astype(np.uint8)

palette = np.zeros((60, 60 * k, 3), dtype=np.uint8)
for i, c in enumerate(centers):
    palette[:, i * 60:(i + 1) * 60] = c
Image.fromarray(palette).save(f"images/palette_k{k}.png")
```

---

## Why K-means

| Alternative | Why K-means was chosen instead |
|---|---|
| Median cut / octree | Not a learning method; K-means adapts to the data and gives better colour accuracy |
| Gaussian mixture model | Slower and more complex with little visual gain |
| DBSCAN | Cannot set the exact number of colours; treats some pixels as noise |
| Hierarchical clustering | Memory grows quadratically with pixel count |
| Autoencoders / CNNs | Need training data, GPU and long training time |

K-means is simple (one main parameter), runs in roughly linear time in the number of pixels, and its centroids are directly usable as palette colours.

---

## Limitations

- **Colour banding** appears at low K in smooth gradients such as skies.
- **Speed**: K-means on multi-megapixel images can be slow.
- **Lossy**: the original cannot be recovered exactly.
- **JPEG does the final shrinking**: to store only a palette plus indices, save as an 8-bit palettised PNG when K <= 256.

---

## Future work

- Use `MiniBatchKMeans` or sample pixels to speed up large images.
- Save as palettised PNG to store a true `k`-colour image.
- Auto-select K using the elbow method or silhouette score.
- Add dithering (Floyd-Steinberg) to reduce banding.
- Add PSNR and SSIM reporting directly inside the main script.
- Build a small web interface (Streamlit / Flask) with a slider for K.
- Compare against neural approaches (autoencoders, VAEs, GANs).

---

## Applications

- Web platforms: faster page load with smaller images
- Storage optimization for large image collections
- Faster image transmission on low-bandwidth networks
- Pre-processing step for other computer vision tasks
- Stylised, poster-like image effects

---

## Author

Kunal
GitHub: [kunalgkk](https://github.com/kunalgkk)
B.Tech CSE (AI and ML), VIT Bhopal University

---

## License

This project is licensed under the MIT License.
