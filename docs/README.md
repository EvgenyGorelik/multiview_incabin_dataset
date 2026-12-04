# Project website

Static research page for the Multi-View In-Cabin Dataset. The page links to the
paper, Hugging Face dataset and viewer, repository, and tutorial. The RGB, depth, and LiDAR previews come from row 963 of the
`scene--rosbag2_2026_05_21-09_10_44` subset on Hugging Face
(timestamp `1779354740842068873`).

Enable it in **Settings → Pages → Build and deployment**:

- Source: **Deploy from a branch**
- Branch: **main**
- Folder: **/docs**

The site will publish at:
https://evgenygorelik.github.io/multiview_incabin_dataset/

Edit `index.html` and `styles.css` to update the page. No build step or JavaScript
framework is needed. `.nojekyll` makes GitHub serve the static files directly.
