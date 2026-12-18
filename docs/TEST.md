This is the first real computer-vision step: get the two camera images into a shape where stereo matching is simple.

The problem

EuRoC has two cameras side by side, about 11 cm apart. In theory a point in the world shows up on the same row in both images and only moves left or right. In practice that isn't true, for two reasons:

1. The lenses bend the image (distortion). Straight lines look curved, mostly near the edges.
2. The cameras aren't perfectly parallel. They are slightly rotated relative to each other, so the same point can land on row 200 in the left image and row 207 in the right.

Rectification fixes both. After it, the two images look as if they came from two ideal, perfectly parallel cameras.

```
Before:                         After rectification:
 left         right              left         right
 ●  (row 200)                    ●  (row 200) ─────── ●  (row 200)
                  ●  (row 207)
```


The four ideas you learn here

1. Pinhole camera model: how a 3D point becomes a pixel

A point at (X, Y, Z) in front of the camera (Z = distance) lands at:

```
u = fx · X/Z + cx
v = fy · Y/Z + cy
```


fx, fy are the focal lengths in pixels and cx, cy is the image centre. Together they make the
matrix K. Things far away (big Z) move toward the centre, which is why far objects look small.

2. Distortion: the lens is not a perfect pinhole

EuRoC uses the radial-tangential model with 4 numbers k1, k2, p1, p2. They describe how much a
pixel is pushed outward or inward depending on its distance from the centre. Undistorting meansreversing that push, so straight lines become straight again.

3. Stereo rectification: make both cameras look the same way

Using the rotation and translation between the two cameras, you compute:
- R1, R2: a small virtual rotation for each camera so both face exactly the same direction
- P1, P2: a new, shared camera matrix, the same for both cameras, with one image shifted by t  baseline
The payoff: to find a left-image point in the right image, you search one row instead of the
whole image. That's a 1D search instead of 2D, which is much faster and much more reliable. ORB-SLAM2's stereo matching depends on this completely.

4. Depth from disparity: the reward

Once rows line up, the horizontal shift between the two images is the disparity: d = u_left − u_right. Depth is then:

```
Z = (f · b) / d
f = focal length (px)
b = baseline (m)
```


For EuRoC, f·b ≈ 47.9 (that's Camera.bf in the original EuRoC.yaml):
- d = 48 px → Z ≈ 1 m
- d = 10 px → Z ≈ 4.8 m
- d = 1 px → Z ≈ 48 m

The key point: far away, a 1-pixel error changes depth by a lot. That's why ORB-SLAM2 treats points as "close" (depth trusted) or "far" (depth not trusted), with the threshold ThDepth = 35 baselines, about 3.9 m.

In practice (OpenCV)

- Get the rectification parameters. Either compute them with cv::stereoRectify, or read the precomputed LEFT.R/P and RIGHT.R/P from the original EuRoC.yaml.
- Call cv::initUndistortRectifyMap once per camera. It builds a lookup table that says, for each output pixel, where to sample in the raw image.
- Call cv::remap on every frame with that table.

How you know it's "correct"

- Put the rectified left and right images side by side and draw horizontal lines across both. The same corners and edges should sit on the same line.
- Match a few features and check the row difference. It should be under about 1 pixel.
- Straight things in the scene (door frames, the checkerboard in the room) should look straight.

In one sentence: rectification turns "find this point anywhere in the other image" into "find it on the same row", and the shift along that row gives you metric depth.
