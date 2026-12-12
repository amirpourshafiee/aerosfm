/* Subpixel alignment of one image patch to another by Gauss-Newton on the
 * zero mean, unit norm intensity difference (so exposure changes cancel).
 *
 * Pixel convention: the center of array element (i, j) is at (i + 0.5,
 * j + 0.5), as in COLMAP. */
#include <math.h>
#include <string.h>

#define MAX_RADIUS 15
#define MAX_SAMPLES ((2 * MAX_RADIUS + 1) * (2 * MAX_RADIUS + 1))

/* Value and gradient at (x, y). Returns 0 outside the image. */
static inline int sample(const unsigned char *img, int w, int h, float x, float y,
                         float *v, float *gx, float *gy)
{
    x -= 0.5f;
    y -= 0.5f;
    if (!(x >= 0.0f && y >= 0.0f && x < (float)(w - 1) && y < (float)(h - 1)))
        return 0;
    int ix = (int)x, iy = (int)y;
    float fx = x - ix, fy = y - iy;
    const unsigned char *p = img + (size_t)iy * w + ix;
    float a = p[0], b = p[1], c = p[w], d = p[w + 1];
    float top = a + fx * (b - a), bottom = c + fx * (d - c);
    *v = top + fy * (bottom - top);
    *gx = (1 - fy) * (b - a) + fy * (d - c);
    *gy = bottom - top;
    return 1;
}

/* Subtract the mean and return the norm of what is left. */
static float center(float *v, int n)
{
    float mean = 0, norm = 0;
    for (int k = 0; k < n; k++)
        mean += v[k];
    mean /= n;
    for (int k = 0; k < n; k++) {
        v[k] -= mean;
        norm += v[k] * v[k];
    }
    return sqrtf(norm);
}

/* Sample offsets (ox, oy) of a patch whose offsets in the reference view are
 * mapped by the row major 2x2 A. */
static int warped_offsets(const double *A, int radius, float *ox, float *oy)
{
    int n = 0;
    for (int dy = -radius; dy <= radius; dy++)
        for (int dx = -radius; dx <= radius; dx++, n++) {
            ox[n] = (float)(A[0] * dx + A[1] * dy);
            oy[n] = (float)(A[2] * dx + A[3] * dy);
        }
    return n;
}

/* The patch at p, zero mean and unit norm. Returns 0 if it leaves the image or
 * is too flat to align to. */
static int make_template(const unsigned char *img, int w, int h, const double *p, int radius,
                         float *T)
{
    float gx, gy;
    int n = 0;
    for (int dy = -radius; dy <= radius; dy++)
        for (int dx = -radius; dx <= radius; dx++, n++)
            if (!sample(img, w, h, (float)(p[0] + dx), (float)(p[1] + dy), &T[n], &gx, &gy))
                return 0;
    float tn = center(T, n);
    if (tn < 2.0f * n / radius)
        return 0;
    for (int k = 0; k < n; k++)
        T[k] /= tn;
    return n;
}

/* Gauss-Newton from shift (in and out) toward template T. Returns 0 on failure;
 * warped, if given, receives the normalized patch at the solution. */
static int fit_template(const float *T, int n, const unsigned char *tgt, int tw, int th,
                        const double *q, const float *ox, const float *oy, double max_shift,
                        double *shift, float *score, float *warped)
{
    float I[MAX_SAMPLES], Jx[MAX_SAMPLES], Jy[MAX_SAMPLES];
    double sx = shift[0], sy = shift[1];
    float zncc = -1.0f;
    for (int iter = 0; iter < 20; iter++) {
        for (int k = 0; k < n; k++)
            if (!sample(tgt, tw, th, (float)(q[0] + sx) + ox[k], (float)(q[1] + sy) + oy[k],
                        &I[k], &Jx[k], &Jy[k]))
                return 0;
        float in = center(I, n);
        center(Jx, n);
        center(Jy, n);
        if (in < 1e-3f)
            return 0;
        double hxx = 0, hxy = 0, hyy = 0, bx = 0, by = 0, dot = 0;
        for (int k = 0; k < n; k++) {
            float v = I[k] / in, jx = Jx[k] / in, jy = Jy[k] / in;
            float e = T[k] - v;
            hxx += jx * jx;
            hxy += jx * jy;
            hyy += jy * jy;
            bx += jx * e;
            by += jy * e;
            dot += T[k] * v;
        }
        zncc = (float)dot;
        if (warped)
            for (int k = 0; k < n; k++)
                warped[k] = I[k] / in;
        double det = hxx * hyy - hxy * hxy;
        if (det <= 1e-12 * (hxx + hyy) * (hxx + hyy)) /* a straight edge */
            return 0;
        double stepx = (hyy * bx - hxy * by) / det;
        double stepy = (hxx * by - hxy * bx) / det;
        double len = sqrt(stepx * stepx + stepy * stepy);
        if (len > 1.0) {
            stepx /= len;
            stepy /= len;
        }
        sx += stepx;
        sy += stepy;
        if (sx * sx + sy * sy > max_shift * max_shift)
            return 0;
        if (len < 0.01)
            break;
    }
    shift[0] = sx;
    shift[1] = sy;
    *score = zncc;
    return 1;
}

static void align_one(const unsigned char *ref, int rw, int rh, const unsigned char *tgt,
                      int tw, int th, const double *p, const double *q, const double *A,
                      int radius, double max_shift, double *shift, float *score)
{
    float T[MAX_SAMPLES], ox[MAX_SAMPLES], oy[MAX_SAMPLES];
    shift[0] = shift[1] = 0;
    *score = -1.0f;
    int n = make_template(ref, rw, rh, p, radius, T);
    if (!n)
        return;
    warped_offsets(A, radius, ox, oy);
    double s[2] = {0, 0};
    float z;
    if (fit_template(T, n, tgt, tw, th, q, ox, oy, max_shift, s, &z, NULL)) {
        shift[0] = s[0];
        shift[1] = s[1];
        *score = z;
    }
}

/* Multiview alignment. Track i owns rows start[i] .. start[i+1]-1 and its first
 * row is the reference view. affine[k] maps reference patch offsets to offsets
 * in the view of row k. Every row is aligned to the reference patch; with
 * consensus, all rows (the reference too) are then aligned again to the average
 * of the patches that agreed, so that no single noisy view sets the position. */
void align_tracks(const unsigned char **images, const int *widths, const int *heights,
                  int n_tracks, const int *start, const int *image_id, const double *xy,
                  const double *affine, int radius, double max_shift, int consensus,
                  double min_score, double *shift, float *score)
{
    if (radius > MAX_RADIUS)
        radius = MAX_RADIUS;
#pragma omp parallel for schedule(dynamic, 64)
    for (int t = 0; t < n_tracks; t++) {
        float T[MAX_SAMPLES], mean[MAX_SAMPLES], patch[MAX_SAMPLES];
        float ox[MAX_SAMPLES], oy[MAX_SAMPLES];
        int a = start[t], b = start[t + 1];
        for (int k = a; k < b; k++) {
            shift[2 * k] = shift[2 * k + 1] = 0;
            score[k] = -1.0f;
        }
        if (b - a < 2)
            continue;
        int r = image_id[a];
        int n = make_template(images[r], widths[r], heights[r], xy + 2 * a, radius, T);
        if (!n)
            continue;
        score[a] = 1.0f;
        memcpy(mean, T, n * sizeof(float));
        int agreeing = 1;
        for (int k = a + 1; k < b; k++) {
            int v = image_id[k];
            double s[2] = {0, 0};
            float z;
            warped_offsets(affine + 4 * k, radius, ox, oy);
            if (!fit_template(T, n, images[v], widths[v], heights[v], xy + 2 * k, ox, oy,
                              max_shift, s, &z, patch))
                continue;
            shift[2 * k] = s[0];
            shift[2 * k + 1] = s[1];
            score[k] = z;
            if (z >= min_score) {
                for (int j = 0; j < n; j++)
                    mean[j] += patch[j];
                agreeing++;
            }
        }
        if (!consensus || agreeing < 2)
            continue;
        float norm = center(mean, n);
        if (norm < 1e-3f)
            continue;
        for (int j = 0; j < n; j++)
            mean[j] /= norm;
        for (int k = a; k < b; k++) {
            if (score[k] < (float)min_score)
                continue;
            int v = image_id[k];
            double s[2] = {shift[2 * k], shift[2 * k + 1]};
            float z;
            warped_offsets(affine + 4 * k, radius, ox, oy);
            if (fit_template(mean, n, images[v], widths[v], heights[v], xy + 2 * k, ox, oy,
                             max_shift, s, &z, NULL)) {
                shift[2 * k] = s[0];
                shift[2 * k + 1] = s[1];
                score[k] = z;
            }
        }
    }
}

/* n independent alignments. Patch i: template around ref_xy[i] in image
 * ref_id[i], searched around tgt_xy[i] in image tgt_id[i], with affine[i]
 * (row major 2x2) mapping template offsets to target offsets. Writes the
 * correction to tgt_xy and the final correlation (-1 when it failed). */
void align_patches(const unsigned char **images, const int *widths, const int *heights, int n,
                   const int *ref_id, const int *tgt_id, const double *ref_xy,
                   const double *tgt_xy, const double *affine, int radius, double max_shift,
                   double *shift, float *score)
{
    if (radius > MAX_RADIUS)
        radius = MAX_RADIUS;
#pragma omp parallel for schedule(dynamic, 256)
    for (int i = 0; i < n; i++) {
        int r = ref_id[i], t = tgt_id[i];
        align_one(images[r], widths[r], heights[r], images[t], widths[t], heights[t],
                  ref_xy + 2 * i, tgt_xy + 2 * i, affine + 4 * i, radius, max_shift,
                  shift + 2 * i, score + i);
    }
}
