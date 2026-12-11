"""Package local NPZ latents and captions; performs no uploads."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from library.latent_tar import package_latents

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output", help="New .tar output path")
    parser.add_argument("--caption-suffix", default="_merged_captions.txt")
    args = parser.parse_args()
    for path in package_latents(args.source, args.output, args.caption_suffix):
        print(path)
