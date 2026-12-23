# Cast emblem

Learn how to turn a closed outline into raised metal with a small rolled rim.
Run these from the folder containing `mark/`.

```sh
greenware build --program mark/emblem.gw.py --out leaf
greenware build --program mark/emblem.gw.py --params '{"design":2,"depth":0.14}' --out cast
```

Design 1 is a G with a leaf. Designs 2 and 3 use other outlines. Compare the outer edge
in silhouette, then look at the highlights from a low angle. Keep the narrowest stroke
wide enough to fit its rounded edge. Reduce the picture to icon size before choosing
the amount of detail. A small gap that closes at that size needs a wider outline.

Design 1 is Greenware’s own mark. The program is Apache-2.0 like the other examples, but the emblem is not part of the
CC0 art. Use your own outline for your own badge.
