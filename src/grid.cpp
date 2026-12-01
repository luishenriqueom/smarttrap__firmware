#include "grid.h"
#include "config.h"

#include <Arduino.h>
#include <SD_MMC.h>
#include <esp_heap_caps.h>
#include <fcntl.h>
#include <img_converters.h>
#include <math.h>
#include <errno.h>
#include <unistd.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#include <stdlib.h>
#include <string.h>

// Mesmas etapas do notebook: cinza, desfoque, divisão pela luz, black-hat,
// limiar de Otsu, abertura horizontal e vertical, Hough, uma reta por linha
// e os quadrados cujo quatro cantos cabem na foto.
//
// A foto inteira em RGB não cabe na PSRAM, e nem duas imagens em cinza de
// 1600×1200. Essas duas ficam em arquivos crus no cartão; a PSRAM guarda a
// faixa de linhas do filtro e o acumulador do Hough. Sem cartão, a escala
// encolhe até caber num único bloco. Os cantos voltam na resolução original.

static const int kMaxSegments = 96;
static const int kTileWidth = 8;
static const int kPointCap = 8000;
static const int kHoughTheta = 51;
static constexpr int kRadiusCap = 128;
static constexpr int kKernelCap = kRadiusCap * 2 + 1;

struct Segment {
  int x1;
  int y1;
  int x2;
  int y2;
  float angle;
  float length;
  char kind;
};

struct FittedLine {
  float vx;
  float vy;
  float x0;
  float y0;
  float support;
};

struct Point {
  int16_t x;
  int16_t y;
};

struct JpegRead {
  const uint8_t *jpeg;
  size_t length;
};

struct GrayWrite {
  const uint8_t *jpeg;
  size_t length;
  uint8_t *gray;
  int fullWidth;
  int fullHeight;
  int workWidth;
  int workHeight;
};

struct CellWrite {
  const uint8_t *jpeg;
  size_t length;
  uint8_t *rgb;
  int x0;
  int y0;
  int width;
  int height;
};

static void *gridAlloc(size_t bytes) {
  void *pointer = heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (pointer == nullptr) {
    pointer = malloc(bytes);
  }
  return pointer;
}

static uint8_t *align4(uint8_t *pointer) {
  uintptr_t value = (uintptr_t)pointer;
  value = (value + 3u) & ~3u;
  return (uint8_t *)value;
}

static size_t houghBins(int width, int height) {
  int diag = (int)hypotf((float)width, (float)height) + 1;
  int rhoCount = diag * 2 + 1;
  return (size_t)kHoughTheta * (size_t)rhoCount;
}

static size_t arenaBytesFor(int width, int height) {
  size_t pixels = (size_t)width * (size_t)height;
  size_t scratch = (size_t)width + (size_t)kTileWidth * (size_t)height;
  size_t points = sizeof(Point) * (size_t)kPointCap * 2;
  size_t accumulator = sizeof(uint16_t) * houghBins(width, height);
  return pixels * 2 + scratch + points + accumulator + 16;
}

static int reflect(int index, int limit) {
  if (limit <= 1) {
    return 0;
  }
  while (index < 0 || index >= limit) {
    if (index < 0) {
      index = -index;
    } else {
      index = 2 * limit - 2 - index;
    }
  }
  return index;
}

static int buildKernel(float sigma, uint16_t *kernel) {
  int radius = (int)ceilf(sigma * 3.0f);
  if (radius < 1) {
    radius = 1;
  }
  if (radius > kRadiusCap) {
    radius = kRadiusCap;
  }
  float sum = 0.0f;
  float weights[kKernelCap];
  for (int offset = -radius; offset <= radius; offset++) {
    float weight = expf(-(float)(offset * offset) / (2.0f * sigma * sigma));
    weights[offset + radius] = weight;
    sum += weight;
  }
  int total = 0;
  int count = radius * 2 + 1;
  for (int index = 0; index < count; index++) {
    int quantized = (int)(weights[index] / sum * 65536.0f + 0.5f);
    if (quantized < 0) {
      quantized = 0;
    }
    if (quantized > 65535) {
      quantized = 65535;
    }
    kernel[index] = (uint16_t)quantized;
    total += quantized;
  }
  int center = (int)kernel[radius] + (65536 - total);
  if (center < 0) {
    center = 0;
  }
  if (center > 65535) {
    center = 65535;
  }
  kernel[radius] = (uint16_t)center;
  return radius;
}

static void blurHorizontal(const uint8_t *src, uint8_t *dst, int width, int height, const uint16_t *kernel, int radius) {
  for (int y = 0; y < height; y++) {
    const uint8_t *row = src + (size_t)y * width;
    uint8_t *out = dst + (size_t)y * width;
    for (int x = 0; x < width; x++) {
      uint32_t sum = 0;
      int x0 = x - radius;
      if (x0 >= 0 && x + radius < width) {
        for (int sample = x0; sample <= x + radius; sample++) {
          sum += (uint32_t)row[sample] * kernel[sample - x0];
        }
      } else {
        for (int sample = x0; sample <= x + radius; sample++) {
          sum += (uint32_t)row[reflect(sample, width)] * kernel[sample - x0];
        }
      }
      out[x] = (uint8_t)(sum >> 16);
    }
    if ((y & 15) == 0) {
      delay(1);
    }
  }
}

// O passe vertical reescreve `image`. `tile` guarda kTileWidth colunas inteiras
// para o filtro não ler o que ele mesmo acabou de gravar.
static void blurVerticalInPlace(uint8_t *image, uint8_t *tile, int tileWidth, int width, int height, const uint16_t *kernel, int radius) {
  for (int x0 = 0; x0 < width; x0 += tileWidth) {
    int cols = width - x0;
    if (cols > tileWidth) {
      cols = tileWidth;
    }
    for (int y = 0; y < height; y++) {
      memcpy(tile + (size_t)y * tileWidth, image + (size_t)y * width + x0, (size_t)cols);
    }
    for (int y = 0; y < height; y++) {
      int y0 = y - radius;
      int y1 = y + radius;
      bool inside = y0 >= 0 && y1 < height;
      for (int col = 0; col < cols; col++) {
        uint32_t sum = 0;
        if (inside) {
          for (int sample = y0; sample <= y1; sample++) {
            sum += (uint32_t)tile[(size_t)sample * tileWidth + col] * kernel[sample - y0];
          }
        } else {
          for (int sample = y0; sample <= y1; sample++) {
            sum += (uint32_t)tile[(size_t)reflect(sample, height) * tileWidth + col] * kernel[sample - y0];
          }
        }
        image[(size_t)y * width + x0 + col] = (uint8_t)(sum >> 16);
      }
      if ((y & 15) == 0) {
        delay(1);
      }
    }
  }
}

static void blur(const uint8_t *src, uint8_t *dst, uint8_t *tile, int tileWidth, int width, int height, float sigma) {
  uint16_t kernel[kKernelCap];
  int radius = buildKernel(sigma, kernel);
  blurHorizontal(src, dst, width, height, kernel, radius);
  blurVerticalInPlace(dst, tile, tileWidth, width, height, kernel, radius);
}

static void extremeHorizontal(const uint8_t *src, uint8_t *dst, int width, int size, bool maximum) {
  int left = (size - 1) / 2;
  int right = size / 2;
  for (int x = 0; x < width; x++) {
    uint8_t value = maximum ? 0 : 255;
    for (int sample = x - left; sample <= x + right; sample++) {
      int index = sample;
      if (index < 0) {
        index = 0;
      } else if (index >= width) {
        index = width - 1;
      }
      uint8_t pixel = src[index];
      if (maximum) {
        if (pixel > value) {
          value = pixel;
        }
      } else if (pixel < value) {
        value = pixel;
      }
    }
    dst[x] = value;
  }
}

static void extremeVerticalInPlace(uint8_t *image, uint8_t *tile, int tileWidth, int width, int height, int size, bool maximum) {
  int left = (size - 1) / 2;
  int right = size / 2;
  for (int x0 = 0; x0 < width; x0 += tileWidth) {
    int cols = width - x0;
    if (cols > tileWidth) {
      cols = tileWidth;
    }
    for (int y = 0; y < height; y++) {
      memcpy(tile + (size_t)y * tileWidth, image + (size_t)y * width + x0, (size_t)cols);
    }
    for (int y = 0; y < height; y++) {
      for (int col = 0; col < cols; col++) {
        uint8_t value = maximum ? 0 : 255;
        for (int sample = y - left; sample <= y + right; sample++) {
          int index = sample;
          if (index < 0) {
            index = 0;
          } else if (index >= height) {
            index = height - 1;
          }
          uint8_t pixel = tile[(size_t)index * tileWidth + col];
          if (maximum) {
            if (pixel > value) {
              value = pixel;
            }
          } else if (pixel < value) {
            value = pixel;
          }
        }
        image[(size_t)y * width + x0 + col] = value;
      }
      if ((y & 31) == 0) {
        delay(1);
      }
    }
  }
}

// `row` cobre uma linha quando src e dst são a mesma imagem. `tile` cobre o
// passe vertical. Os dois são pequenos: a terceira imagem inteira não cabe.
static void rectExtreme(const uint8_t *src, uint8_t *dst, uint8_t *row, uint8_t *tile, int tileWidth, int width, int height, int kernelW, int kernelH, bool maximum) {
  if (src != dst) {
    for (int y = 0; y < height; y++) {
      extremeHorizontal(src + (size_t)y * width, dst + (size_t)y * width, width, kernelW, maximum);
      if ((y & 15) == 0) {
        delay(1);
      }
    }
  } else {
    for (int y = 0; y < height; y++) {
      memcpy(row, dst + (size_t)y * width, (size_t)width);
      extremeHorizontal(row, dst + (size_t)y * width, width, kernelW, maximum);
      if ((y & 15) == 0) {
        delay(1);
      }
    }
  }
  extremeVerticalInPlace(dst, tile, tileWidth, width, height, kernelH, maximum);
}

static int otsuThreshold(const uint8_t *image, int count) {
  uint32_t hist[256];
  memset(hist, 0, sizeof(hist));
  for (int index = 0; index < count; index++) {
    hist[image[index]] += 1;
  }
  uint64_t sumAll = 0;
  for (int level = 0; level < 256; level++) {
    sumAll += (uint64_t)level * hist[level];
  }
  uint64_t sumBack = 0;
  uint32_t weightBack = 0;
  double best = -1.0;
  int threshold = 0;
  for (int level = 0; level < 256; level++) {
    weightBack += hist[level];
    if (weightBack == 0) {
      continue;
    }
    uint32_t weightFore = (uint32_t)count - weightBack;
    if (weightFore == 0) {
      break;
    }
    sumBack += (uint64_t)level * hist[level];
    double meanBack = (double)sumBack / (double)weightBack;
    double meanFore = (double)(sumAll - sumBack) / (double)weightFore;
    double variance = (double)weightBack * (double)weightFore * (meanBack - meanFore) * (meanBack - meanFore);
    if (variance > best) {
      best = variance;
      threshold = level;
    }
  }
  return threshold;
}

static bool jpegDimensions(const uint8_t *jpeg, size_t length, int *width, int *height) {
  size_t at = 2;
  while (at + 8 < length) {
    if (jpeg[at] != 0xFF) {
      at += 1;
      continue;
    }
    uint8_t marker = jpeg[at + 1];
    if (marker == 0xD8 || marker == 0xD9 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) {
      at += 2;
      continue;
    }
    uint16_t segment = ((uint16_t)jpeg[at + 2] << 8) | jpeg[at + 3];
    if (segment < 2 || at + 2 + segment > length) {
      return false;
    }
    if (marker == 0xC0 || marker == 0xC2) {
      *height = ((int)jpeg[at + 5] << 8) | jpeg[at + 6];
      *width = ((int)jpeg[at + 7] << 8) | jpeg[at + 8];
      return *width > 16 && *height > 16;
    }
    at += 2 + segment;
  }
  return false;
}

static size_t readJpeg(void *arg, size_t index, uint8_t *buf, size_t len) {
  JpegRead *job = (JpegRead *)arg;
  if (index >= job->length) {
    return 0;
  }
  if (index + len > job->length) {
    len = job->length - index;
  }
  if (buf != nullptr) {
    memcpy(buf, job->jpeg + index, len);
  }
  return len;
}

static bool writeGray(void *arg, uint16_t x, uint16_t y, uint16_t w, uint16_t h, uint8_t *data) {
  if (data == nullptr) {
    return true;
  }
  GrayWrite *job = (GrayWrite *)arg;
  bool packed = job->workWidth == job->fullWidth - job->fullWidth / 4 && job->workHeight == job->fullHeight - job->fullHeight / 4;
  for (uint16_t row = 0; row < h; row++) {
    int yy = (int)y + row;
    if (yy < 0 || yy >= job->fullHeight) {
      continue;
    }
    int destY;
    if (packed) {
      if ((yy % 4) == 3) {
        continue;
      }
      destY = yy - yy / 4;
    } else {
      destY = (int)((int32_t)yy * job->workHeight / job->fullHeight);
    }
    if (destY < 0 || destY >= job->workHeight) {
      continue;
    }
    for (uint16_t col = 0; col < w; col++) {
      int xx = (int)x + col;
      if (xx < 0 || xx >= job->fullWidth) {
        continue;
      }
      int destX;
      if (packed) {
        if ((xx % 4) == 3) {
          continue;
        }
        destX = xx - xx / 4;
      } else {
        destX = (int)((int32_t)xx * job->workWidth / job->fullWidth);
        int x0 = (int)(((int32_t)destX * job->fullWidth + job->workWidth - 1) / job->workWidth);
        int x1 = (int)(((int32_t)(destX + 1) * job->fullWidth - 1) / job->workWidth);
        int y0 = (int)(((int32_t)destY * job->fullHeight + job->workHeight - 1) / job->workHeight);
        int y1 = (int)(((int32_t)(destY + 1) * job->fullHeight - 1) / job->workHeight);
        if (xx != (x0 + x1) / 2 || yy != (y0 + y1) / 2) {
          continue;
        }
      }
      if (destX < 0 || destX >= job->workWidth) {
        continue;
      }
      const uint8_t *pixel = data + ((size_t)row * w + col) * 3;
      job->gray[(size_t)destY * job->workWidth + destX] =
          (uint8_t)((pixel[0] * 30 + pixel[1] * 59 + pixel[2] * 11) / 100);
    }
  }
  return true;
}

static bool writeCell(void *arg, uint16_t x, uint16_t y, uint16_t w, uint16_t h, uint8_t *data) {
  if (data == nullptr) {
    return true;
  }
  CellWrite *job = (CellWrite *)arg;
  for (uint16_t row = 0; row < h; row++) {
    int yy = (int)y + row;
    if (yy < job->y0 || yy >= job->y0 + job->height) {
      continue;
    }
    int destY = yy - job->y0;
    int col0 = 0;
    int copy = w;
    if ((int)x < job->x0) {
      col0 = job->x0 - (int)x;
    }
    if ((int)x + copy > job->x0 + job->width) {
      copy = job->x0 + job->width - (int)x;
    }
    if (col0 >= copy) {
      continue;
    }
    memcpy(
        job->rgb + ((size_t)destY * job->width + ((int)x + col0 - job->x0)) * 3,
        data + ((size_t)row * w + col0) * 3,
        (size_t)(copy - col0) * 3);
  }
  return true;
}

static float angleDifference(float first, float second) {
  float difference = fabsf(first - second);
  while (difference >= 180.0f) {
    difference -= 180.0f;
  }
  return difference < 180.0f - difference ? difference : 180.0f - difference;
}

static float pointLineDistance(float px, float py, float x1, float y1, float x2, float y2) {
  float denominator = hypotf(x2 - x1, y2 - y1);
  if (denominator < 1e-6f) {
    return hypotf(px - x1, py - y1);
  }
  return fabsf((y2 - y1) * px - (x2 - x1) * py + x2 * y1 - y2 * x1) / denominator;
}

static int comparePointX(const void *left, const void *right) {
  return (int)((const Point *)left)->x - (int)((const Point *)right)->x;
}

static int comparePointY(const void *left, const void *right) {
  return (int)((const Point *)left)->y - (int)((const Point *)right)->y;
}

static void pushSegment(Segment *segments, int *count, Segment segment) {
  if (*count < kMaxSegments) {
    segments[*count] = segment;
    *count += 1;
    return;
  }
  int shortest = 0;
  for (int index = 1; index < *count; index++) {
    if (segments[index].length < segments[shortest].length) {
      shortest = index;
    }
  }
  if (segment.length > segments[shortest].length) {
    segments[shortest] = segment;
  }
}

struct Plane {
  int fd;
  int width;
  int height;
};

// O DMA do cartão falha com buffer na PSRAM acima de 48 KB. Cada linha passa
// por 512 bytes na RAM interna.
static bool planeTransfer(const Plane *plane, int y, uint8_t *row, bool writing) {
  if (plane == nullptr || plane->fd < 0 || row == nullptr || y < 0 || y >= plane->height) {
    return false;
  }
  if (lseek(plane->fd, (off_t)y * plane->width, SEEK_SET) < 0) {
    return false;
  }
  alignas(16) static uint8_t block[512];
  size_t done = 0;
  size_t width = (size_t)plane->width;
  while (done < width) {
    size_t ask = width - done;
    if (ask > sizeof(block)) {
      ask = sizeof(block);
    }
    if (writing) {
      memcpy(block, row + done, ask);
      int wrote = ::write(plane->fd, block, ask);
      if (wrote != (int)ask) {
        return false;
      }
    } else {
      int read = ::read(plane->fd, block, ask);
      if (read != (int)ask) {
        return false;
      }
      memcpy(row + done, block, ask);
    }
    done += ask;
  }
  return true;
}

static bool planeRead(const Plane *plane, int y, uint8_t *row) {
  return planeTransfer(plane, y, row, false);
}

static bool planeWrite(const Plane *plane, int y, const uint8_t *row) {
  return planeTransfer(plane, y, const_cast<uint8_t *>(row), true);
}

static void houghSegments(const uint8_t *mask, int width, int height, char kind, Segment *segments, int *count, Point *points, Point *selected, uint16_t *accumulator, size_t accumulatorCount, const Plane *plane, uint8_t *rowBuf) {
  int total = 0;
  if (plane == nullptr) {
    int pixels = width * height;
    for (int index = 0; index < pixels; index++) {
      if (mask[index]) {
        total += 1;
      }
    }
  } else {
    for (int y = 0; y < height; y++) {
      if (!planeRead(plane, y, rowBuf)) {
        return;
      }
      for (int x = 0; x < width; x++) {
        if (rowBuf[x]) {
          total += 1;
        }
      }
      if ((y & 31) == 0) {
        delay(1);
      }
    }
  }
  if (total < 2) {
    return;
  }
  int stride = total > kPointCap ? (total + kPointCap - 1) / kPointCap : 1;
  if (points == nullptr || selected == nullptr || accumulator == nullptr) {
    return;
  }
  int pointCount = 0;
  int seen = 0;
  for (int y = 0; y < height && pointCount < kPointCap; y++) {
    const uint8_t *row = nullptr;
    if (plane == nullptr) {
      row = mask + (size_t)y * width;
    } else {
      if (!planeRead(plane, y, rowBuf)) {
        return;
      }
      row = rowBuf;
    }
    for (int x = 0; x < width && pointCount < kPointCap; x++) {
      if (!row[x]) {
        continue;
      }
      if (seen % stride == 0) {
        points[pointCount].x = (int16_t)x;
        points[pointCount].y = (int16_t)y;
        pointCount += 1;
      }
      seen += 1;
    }
  }

  int thetaStart[2];
  int thetaStop[2];
  int ranges = 1;
  if (kind == 'h') {
    thetaStart[0] = 65;
    thetaStop[0] = 115;
  } else {
    thetaStart[0] = 0;
    thetaStop[0] = 25;
    thetaStart[1] = 155;
    thetaStop[1] = 179;
    ranges = 2;
  }
  int thetaCount = 0;
  for (int range = 0; range < ranges; range++) {
    thetaCount += thetaStop[range] - thetaStart[range] + 1;
  }
  int diag = (int)hypotf((float)width, (float)height) + 1;
  int rhoCount = diag * 2 + 1;
  if ((size_t)thetaCount * (size_t)rhoCount > accumulatorCount) {
    Serial.println("Grade: Hough maior que a arena");
    return;
  }
  memset(accumulator, 0, sizeof(uint16_t) * (size_t)thetaCount * (size_t)rhoCount);

  int thetaOf[128];
  float cosine[128];
  float sine[128];
  int thetaIndex = 0;
  for (int range = 0; range < ranges; range++) {
    for (int theta = thetaStart[range]; theta <= thetaStop[range]; theta++) {
      thetaOf[thetaIndex] = theta;
      float radians = (float)theta * (float)M_PI / 180.0f;
      cosine[thetaIndex] = cosf(radians);
      sine[thetaIndex] = sinf(radians);
      thetaIndex += 1;
    }
  }

  for (int point = 0; point < pointCount; point++) {
    float x = points[point].x;
    float y = points[point].y;
    for (int theta = 0; theta < thetaCount; theta++) {
      int rho = (int)lroundf(x * cosine[theta] + y * sine[theta]) + diag;
      if (rho < 0 || rho >= rhoCount) {
        continue;
      }
      uint16_t *bin = accumulator + (size_t)theta * rhoCount + rho;
      if (*bin < 65535) {
        *bin += 1;
      }
    }
    if ((point & 4095) == 0) {
      delay(1);
    }
  }

  struct Peak {
    int votes;
    int theta;
    int rho;
  };
  Peak peaks[64];
  int peakCount = 0;
  for (int theta = 0; theta < thetaCount; theta++) {
    const uint16_t *row = accumulator + (size_t)theta * rhoCount;
    for (int rho = 2; rho < rhoCount - 2; rho++) {
      int votes = row[rho];
      int minVotes = width / 24;
      if (minVotes < 24) {
        minVotes = 24;
      }
      if (votes < minVotes || votes < row[rho - 1] || votes < row[rho + 1]) {
        continue;
      }
      Peak peak = {votes, thetaOf[theta], rho - diag};
      if (peakCount < 64) {
        peaks[peakCount] = peak;
        peakCount += 1;
        continue;
      }
      int weakest = 0;
      for (int index = 1; index < 64; index++) {
        if (peaks[index].votes < peaks[weakest].votes) {
          weakest = index;
        }
      }
      if (votes > peaks[weakest].votes) {
        peaks[weakest] = peak;
      }
    }
  }
  for (int index = 1; index < peakCount; index++) {
    Peak key = peaks[index];
    int slot = index;
    while (slot > 0 && peaks[slot - 1].votes < key.votes) {
      peaks[slot] = peaks[slot - 1];
      slot -= 1;
    }
    peaks[slot] = key;
  }

  Peak kept[24];
  int keptCount = 0;
  for (int index = 0; index < peakCount && keptCount < 24; index++) {
    bool near = false;
    for (int other = 0; other < keptCount; other++) {
      int deltaTheta = peaks[index].theta - kept[other].theta;
      if (deltaTheta < 0) {
        deltaTheta = -deltaTheta;
      }
      int deltaRho = peaks[index].rho - kept[other].rho;
      if (deltaRho < 0) {
        deltaRho = -deltaRho;
      }
      if (deltaTheta <= 2 && deltaRho <= 4) {
        near = true;
        break;
      }
    }
    if (!near) {
      kept[keptCount] = peaks[index];
      keptCount += 1;
    }
  }

  int minLength = width * 5 / 100;
  if (minLength < 40) {
    minLength = 40;
  }
  int maxGap = width * 16 / 1000;
  if (maxGap < 15) {
    maxGap = 15;
  }
  for (int peak = 0; peak < keptCount; peak++) {
    float radians = (float)kept[peak].theta * (float)M_PI / 180.0f;
    float cosinePeak = cosf(radians);
    float sinePeak = sinf(radians);
    int selectedCount = 0;
    for (int point = 0; point < pointCount; point++) {
      float distance = fabsf(points[point].x * cosinePeak + points[point].y * sinePeak - (float)kept[peak].rho);
      if (distance > 2.5f) {
        continue;
      }
      selected[selectedCount] = points[point];
      selectedCount += 1;
    }
    if (selectedCount < 2) {
      continue;
    }
    qsort(selected, (size_t)selectedCount, sizeof(Point), kind == 'h' ? comparePointX : comparePointY);
    int start = 0;
    for (int index = 1; index <= selectedCount; index++) {
      int gap = 999;
      if (index < selectedCount) {
        gap = kind == 'h' ? selected[index].x - selected[index - 1].x : selected[index].y - selected[index - 1].y;
        if (gap < 0) {
          gap = -gap;
        }
      }
      if (gap <= maxGap && index != selectedCount) {
        continue;
      }
      int x1 = selected[start].x;
      int y1 = selected[start].y;
      int x2 = selected[index - 1].x;
      int y2 = selected[index - 1].y;
      float length = hypotf((float)(x2 - x1), (float)(y2 - y1));
      if (length >= minLength) {
        float angle = atan2f((float)(y2 - y1), (float)(x2 - x1)) * 180.0f / (float)M_PI;
        if (angle >= 90.0f) {
          angle -= 180.0f;
        }
        if (angle < -90.0f) {
          angle += 180.0f;
        }
        Segment segment = {x1, y1, x2, y2, angle, length, kind};
        pushSegment(segments, count, segment);
      }
      start = index;
    }
    delay(1);
  }
}

static int clusterSegments(const Segment *segments, int count, char kind, float tolerance, int *groupOf) {
  int longest[kMaxSegments];
  for (int index = 0; index < kMaxSegments; index++) {
    longest[index] = -1;
  }
  int groups = 0;
  for (int index = 0; index < count; index++) {
    groupOf[index] = -1;
    if (segments[index].kind != kind) {
      continue;
    }
    float midX = (segments[index].x1 + segments[index].x2) * 0.5f;
    float midY = (segments[index].y1 + segments[index].y2) * 0.5f;
    int placed = -1;
    for (int group = 0; group < groups; group++) {
      int other = longest[group];
      if (other < 0) {
        continue;
      }
      if (angleDifference(segments[index].angle, segments[other].angle) > 7.0f) {
        continue;
      }
      float distance = pointLineDistance(midX, midY, segments[other].x1, segments[other].y1, segments[other].x2, segments[other].y2);
      float reverse = pointLineDistance(
          (segments[other].x1 + segments[other].x2) * 0.5f,
          (segments[other].y1 + segments[other].y2) * 0.5f,
          segments[index].x1,
          segments[index].y1,
          segments[index].x2,
          segments[index].y2);
      if (distance < tolerance && reverse < tolerance) {
        placed = group;
        break;
      }
    }
    if (placed < 0) {
      longest[groups] = index;
      placed = groups;
      groups += 1;
    } else if (segments[index].length > segments[longest[placed]].length) {
      longest[placed] = index;
    }
    groupOf[index] = placed;
  }
  return groups;
}

static bool fitGroup(const Segment *segments, int count, const int *groupOf, int group, char kind, FittedLine *line) {
  float sumX = 0.0f;
  float sumY = 0.0f;
  float support = 0.0f;
  int points = 0;
  for (int index = 0; index < count; index++) {
    if (groupOf[index] != group || segments[index].kind != kind) {
      continue;
    }
    sumX += segments[index].x1 + segments[index].x2;
    sumY += segments[index].y1 + segments[index].y2;
    support += segments[index].length;
    points += 2;
  }
  if (points < 2) {
    return false;
  }
  float meanX = sumX / (float)points;
  float meanY = sumY / (float)points;
  float xx = 0.0f;
  float xy = 0.0f;
  float yy = 0.0f;
  for (int index = 0; index < count; index++) {
    if (groupOf[index] != group || segments[index].kind != kind) {
      continue;
    }
    float dx1 = segments[index].x1 - meanX;
    float dy1 = segments[index].y1 - meanY;
    float dx2 = segments[index].x2 - meanX;
    float dy2 = segments[index].y2 - meanY;
    xx += dx1 * dx1 + dx2 * dx2;
    xy += dx1 * dy1 + dx2 * dy2;
    yy += dy1 * dy1 + dy2 * dy2;
  }
  float angle = 0.5f * atan2f(2.0f * xy, xx - yy);
  line->vx = cosf(angle);
  line->vy = sinf(angle);
  line->x0 = meanX;
  line->y0 = meanY;
  line->support = support;
  return true;
}

static float yAt(const FittedLine *line, float x) {
  if (fabsf(line->vx) < 1e-6f) {
    return line->y0;
  }
  return line->y0 + (x - line->x0) / line->vx * line->vy;
}

static float xAt(const FittedLine *line, float y) {
  if (fabsf(line->vy) < 1e-6f) {
    return line->x0;
  }
  return line->x0 + (y - line->y0) / line->vy * line->vx;
}

static void sortLines(FittedLine *lines, int count, bool horizontal, float mid) {
  for (int index = 1; index < count; index++) {
    FittedLine key = lines[index];
    float keyAt = horizontal ? yAt(&key, mid) : xAt(&key, mid);
    int slot = index;
    while (slot > 0) {
      float previous = horizontal ? yAt(&lines[slot - 1], mid) : xAt(&lines[slot - 1], mid);
      if (previous <= keyAt) {
        break;
      }
      lines[slot] = lines[slot - 1];
      slot -= 1;
    }
    lines[slot] = key;
  }
}

static int dedupLines(FittedLine *lines, int count, bool horizontal, float mid, float gap) {
  if (count == 0) {
    return 0;
  }
  int kept = 1;
  for (int index = 1; index < count; index++) {
    float here = horizontal ? yAt(&lines[index], mid) : xAt(&lines[index], mid);
    float previous = horizontal ? yAt(&lines[kept - 1], mid) : xAt(&lines[kept - 1], mid);
    float delta = here - previous;
    if (delta < 0) {
      delta = -delta;
    }
    if (delta > gap) {
      lines[kept] = lines[index];
      kept += 1;
    } else if (lines[index].support > lines[kept - 1].support) {
      lines[kept - 1] = lines[index];
    }
  }
  return kept;
}

static bool intersectLines(const FittedLine *first, const FittedLine *second, float *x, float *y) {
  float determinant = first->vx * second->vy - first->vy * second->vx;
  if (fabsf(determinant) < 1e-6f) {
    return false;
  }
  float t = ((second->x0 - first->x0) * second->vy - (second->y0 - first->y0) * second->vx) / determinant;
  *x = first->x0 + t * first->vx;
  *y = first->y0 + t * first->vy;
  return true;
}

static int collectLines(const Segment *segments, int count, char kind, float minSupport, float tolerance, FittedLine *lines, int maxLines) {
  int groupOf[kMaxSegments];
  int groups = clusterSegments(segments, count, kind, tolerance, groupOf);
  int found = 0;
  for (int group = 0; group < groups && found < maxLines; group++) {
    float support = 0.0f;
    for (int index = 0; index < count; index++) {
      if (groupOf[index] == group && segments[index].kind == kind) {
        support += segments[index].length;
      }
    }
    if (support < minSupport) {
      continue;
    }
    if (fitGroup(segments, count, groupOf, group, kind, &lines[found])) {
      found += 1;
    }
  }
  return found;
}

static int buildMask(uint8_t *gray, uint8_t *extra, uint8_t *row, uint8_t *tile, int tileWidth, int width, int height) {
  int count = width * height;
  blur(gray, extra, tile, tileWidth, width, height, 1.1f);
  float sigma = (float)width * 0.025f;
  if (sigma < 20.0f) {
    sigma = 20.0f;
  }
  blur(extra, gray, tile, tileWidth, width, height, sigma);
  for (int index = 0; index < count; index++) {
    int light = gray[index];
    if (light < 1) {
      light = 1;
    }
    int flat = extra[index] * 255 / light;
    extra[index] = (uint8_t)(flat > 255 ? 255 : flat);
  }
  int kernel = (int)lroundf((float)width * 15.0f / 1600.0f);
  if (kernel < 9) {
    kernel = 9;
  }
  if ((kernel & 1) == 0) {
    kernel += 1;
  }
  rectExtreme(extra, gray, row, tile, tileWidth, width, height, kernel, kernel, true);
  rectExtreme(gray, gray, row, tile, tileWidth, width, height, kernel, kernel, false);
  for (int index = 0; index < count; index++) {
    int closed = gray[index];
    int flat = extra[index];
    gray[index] = (uint8_t)(closed > flat ? closed - flat : 0);
  }
  int threshold = otsuThreshold(gray, count);
  for (int index = 0; index < count; index++) {
    gray[index] = gray[index] > threshold ? 255 : 0;
  }
  return kernel;
}

static void opening(const uint8_t *mask, uint8_t *opened, uint8_t *row, uint8_t *tile, int tileWidth, int width, int height, int kernelW, int kernelH) {
  for (int y = 0; y < height; y++) {
    extremeHorizontal(mask + (size_t)y * width, opened + (size_t)y * width, width, kernelW, false);
    if ((y & 15) == 0) {
      delay(1);
    }
  }
  extremeVerticalInPlace(opened, tile, tileWidth, width, height, kernelH, false);
  for (int y = 0; y < height; y++) {
    memcpy(row, opened + (size_t)y * width, (size_t)width);
    extremeHorizontal(row, opened + (size_t)y * width, width, kernelW, true);
    if ((y & 15) == 0) {
      delay(1);
    }
  }
  extremeVerticalInPlace(opened, tile, tileWidth, width, height, kernelH, true);
}

static int fitCells(Segment *segments, int segmentCount, int width, int height, int fullWidth, int fullHeight, GridCell *cells, int maxCells);

static int cellsFromMask(const uint8_t *mask, uint8_t *opened, uint8_t *row, uint8_t *tile, int tileWidth, Point *points, Point *selected, uint16_t *accumulator, size_t accumulatorCount, int width, int height, int fullWidth, int fullHeight, GridCell *cells, int maxCells) {
  int horizontalLength = (int)lroundf((float)width * 0.032f);
  if (horizontalLength < 31) {
    horizontalLength = 31;
  }
  int verticalLength = (int)lroundf((float)height * 0.042f);
  if (verticalLength < 31) {
    verticalLength = 31;
  }
  Segment segments[kMaxSegments];
  int segmentCount = 0;
  opening(mask, opened, row, tile, tileWidth, width, height, horizontalLength, 3);
  houghSegments(opened, width, height, 'h', segments, &segmentCount, points, selected, accumulator, accumulatorCount, nullptr, nullptr);
  opening(mask, opened, row, tile, tileWidth, width, height, 3, verticalLength);
  houghSegments(opened, width, height, 'v', segments, &segmentCount, points, selected, accumulator, accumulatorCount, nullptr, nullptr);

  return fitCells(segments, segmentCount, width, height, fullWidth, fullHeight, cells, maxCells);
}

static int fitCells(Segment *segments, int segmentCount, int width, int height, int fullWidth, int fullHeight, GridCell *cells, int maxCells) {
  float tolerance = (float)width * 0.01f;
  if (tolerance < 10.0f) {
    tolerance = 10.0f;
  }
  FittedLine horizontal[12];
  FittedLine vertical[12];
  int horizontalCount = collectLines(segments, segmentCount, 'h', (float)width * 0.18f, tolerance, horizontal, 12);
  int verticalCount = collectLines(segments, segmentCount, 'v', (float)height * 0.15f, tolerance, vertical, 12);
  sortLines(horizontal, horizontalCount, true, (float)width * 0.5f);
  sortLines(vertical, verticalCount, false, (float)height * 0.5f);
  float gap = (float)width * 0.025f;
  if (gap < 30.0f) {
    gap = 30.0f;
  }
  horizontalCount = dedupLines(horizontal, horizontalCount, true, (float)width * 0.5f, gap);
  verticalCount = dedupLines(vertical, verticalCount, false, (float)height * 0.5f, gap);
  Serial.printf("Grade: %d linhas horizontais, %d verticais\n", horizontalCount, verticalCount);
  if (horizontalCount < 2 || verticalCount < 2 || maxCells < 1) {
    return 0;
  }

  float scaleX = (float)fullWidth / (float)width;
  float scaleY = (float)fullHeight / (float)height;
  int found = 0;
  for (int row = 0; row < horizontalCount - 1 && found < maxCells; row++) {
    for (int col = 0; col < verticalCount - 1 && found < maxCells; col++) {
      float xs[4];
      float ys[4];
      const FittedLine *top = &horizontal[row];
      const FittedLine *bottom = &horizontal[row + 1];
      const FittedLine *left = &vertical[col];
      const FittedLine *right = &vertical[col + 1];
      if (!intersectLines(top, left, &xs[0], &ys[0]) || !intersectLines(top, right, &xs[1], &ys[1]) ||
          !intersectLines(bottom, right, &xs[2], &ys[2]) || !intersectLines(bottom, left, &xs[3], &ys[3])) {
        continue;
      }
      float minX = xs[0];
      float maxX = xs[0];
      float minY = ys[0];
      float maxY = ys[0];
      for (int corner = 1; corner < 4; corner++) {
        if (xs[corner] < minX) {
          minX = xs[corner];
        }
        if (xs[corner] > maxX) {
          maxX = xs[corner];
        }
        if (ys[corner] < minY) {
          minY = ys[corner];
        }
        if (ys[corner] > maxY) {
          maxY = ys[corner];
        }
      }
      if (minX < -5.0f || minY < -5.0f || maxX > (float)width + 5.0f || maxY > (float)height + 5.0f) {
        continue;
      }
      if (maxX - minX < 40.0f || maxY - minY < 40.0f) {
        continue;
      }
      GridCell *cell = &cells[found];
      cell->row = row;
      cell->col = col;
      for (int corner = 0; corner < 4; corner++) {
        cell->x[corner] = xs[corner] * scaleX;
        cell->y[corner] = ys[corner] * scaleY;
      }
      found += 1;
    }
  }
  return found;
}

static int findTrapCellsInRam(const uint8_t *jpeg, size_t length, GridCell *cells, int maxCells) {
  if (jpeg == nullptr || length < 32 || cells == nullptr || maxCells < 1) {
    return 0;
  }
  int fullWidth = 0;
  int fullHeight = 0;
  if (!jpegDimensions(jpeg, length, &fullWidth, &fullHeight)) {
    Serial.println("Grade: JPEG sem tamanho");
    return 0;
  }
  int workWidth = fullWidth - fullWidth / 4;
  int workHeight = fullHeight - fullHeight / 4;
  if (workWidth < 64 || workHeight < 64) {
    return 0;
  }
  size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM);
  size_t budget = largest > 16384 ? largest - 16384 : largest;
  while (workWidth >= 96 && arenaBytesFor(workWidth, workHeight) > budget) {
    int nextWidth = workWidth - 8;
    int nextHeight = (int)((int32_t)fullHeight * nextWidth / fullWidth);
    if (nextWidth < 96 || nextHeight < 64) {
      break;
    }
    workWidth = nextWidth;
    workHeight = nextHeight;
  }
  size_t bytes = arenaBytesFor(workWidth, workHeight);
  if (bytes > budget) {
    Serial.printf(
        "Grade: sem memória para a foto (%u bytes, maior bloco %u)\n",
        (unsigned)bytes,
        (unsigned)largest);
    return 0;
  }
  uint8_t *arena = (uint8_t *)gridAlloc(bytes);
  if (arena == nullptr) {
    Serial.printf(
        "Grade: sem memória para a foto (%u bytes, maior bloco %u)\n",
        (unsigned)bytes,
        (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM));
    return 0;
  }
  size_t pixels = (size_t)workWidth * (size_t)workHeight;
  uint8_t *gray = arena;
  uint8_t *extra = arena + pixels;
  uint8_t *row = extra + pixels;
  uint8_t *tile = row + workWidth;
  Point *points = (Point *)align4(tile + (size_t)kTileWidth * (size_t)workHeight);
  Point *selected = points + kPointCap;
  uint16_t *accumulator = (uint16_t *)align4((uint8_t *)(selected + kPointCap));
  size_t accumulatorCount = houghBins(workWidth, workHeight);
  memset(gray, 0, pixels);
  GrayWrite grayJob = {jpeg, length, gray, fullWidth, fullHeight, workWidth, workHeight};
  uint32_t started = millis();
  Serial.printf("Grade: trabalho %dx%d (%u bytes, bloco %u)\n", workWidth, workHeight, (unsigned)bytes, (unsigned)largest);
  bool decoded = esp_jpg_decode(length, JPG_SCALE_NONE, readJpeg, writeGray, &grayJob) == ESP_OK;
  if (!decoded) {
    free(arena);
    Serial.println("Grade: falha ao decodificar");
    return 0;
  }
  buildMask(gray, extra, row, tile, kTileWidth, workWidth, workHeight);
  int found = cellsFromMask(
      gray,
      extra,
      row,
      tile,
      kTileWidth,
      points,
      selected,
      accumulator,
      accumulatorCount,
      workWidth,
      workHeight,
      fullWidth,
      fullHeight,
      cells,
      maxCells);
  free(arena);
  Serial.printf("Grade: %d quadrados em %lu ms\n", found, (unsigned long)(millis() - started));
  return found;
}

struct SlideBuf {
  uint8_t *strip;
  uint8_t *delayRows;
  uint8_t *out;
  uint8_t *extra;
  int width;
};

struct KernelCtx {
  const uint16_t *kernel;
  int radius;
};

struct ExtremeCtx {
  int kernel;
  bool maximum;
};

struct CardDecode {
  const uint8_t *jpeg;
  size_t length;
  Plane *plane;
  uint8_t *band;
  uint16_t filled[48];
  int bandRows;
  int origin;
  bool ok;
};

static int edgeIndex(int index, int limit, bool mirrored) {
  if (mirrored) {
    return reflect(index, limit);
  }
  if (index < 0) {
    return 0;
  }
  if (index >= limit) {
    return limit - 1;
  }
  return index;
}

static bool loadPlaneRow(const Plane *plane, int index, bool mirrored, uint8_t *dest) {
  return planeRead(plane, edgeIndex(index, plane->height, mirrored), dest);
}

static bool verticalSlide(Plane *src, Plane *dst, int left, int right, bool mirrored, SlideBuf *buf, void (*apply)(uint8_t **rows, int count, int width, uint8_t *out, void *ctx), void *ctx, const char *label) {
  int window = left + right + 1;
  if (window < 1 || window > kKernelCap || left > kRadiusCap || buf->width != src->width) {
    return false;
  }
  int delayN = src->fd == dst->fd ? left : 0;
  int head = 0;
  for (int slot = 0; slot < window; slot++) {
    if (!loadPlaneRow(src, slot - left, mirrored, buf->strip + (size_t)slot * buf->width)) {
      return false;
    }
  }
  uint8_t *rows[kKernelCap];
  for (int y = 0; y < src->height; y++) {
    for (int logical = 0; logical < window; logical++) {
      int slot = (head + logical) % window;
      rows[logical] = buf->strip + (size_t)slot * buf->width;
    }
    apply(rows, window, buf->width, buf->out, ctx);
    if (delayN == 0) {
      if (!planeWrite(dst, y, buf->out)) {
        return false;
      }
    } else {
      int slot = y % delayN;
      if (y >= delayN) {
        if (!planeWrite(dst, y - delayN, buf->delayRows + (size_t)slot * buf->width)) {
          return false;
        }
      }
      memcpy(buf->delayRows + (size_t)slot * buf->width, buf->out, (size_t)buf->width);
    }
    if (y + 1 < src->height) {
      int oldest = head;
      head = (head + 1) % window;
      if (!loadPlaneRow(src, y + right + 1, mirrored, buf->strip + (size_t)oldest * buf->width)) {
        return false;
      }
    }
    if ((y & 15) == 0) {
      delay(1);
    }
    if (label != nullptr && (y % 400) == 0) {
      Serial.printf("Grade: %s %d/%d\n", label, y, src->height);
    }
  }
  int firstPending = delayN > 0 && delayN < src->height ? src->height - delayN : 0;
  if (delayN == 0) {
    firstPending = src->height;
  }
  for (int y = firstPending; y < src->height; y++) {
    int slot = y % delayN;
    if (!planeWrite(dst, y, buf->delayRows + (size_t)slot * buf->width)) {
      return false;
    }
  }
  return true;
}

static bool horizontalMap(Plane *src, Plane *dst, SlideBuf *buf, void (*apply)(const uint8_t *srcRow, uint8_t *dstRow, int width, void *ctx), void *ctx) {
  for (int y = 0; y < src->height; y++) {
    if (!planeRead(src, y, buf->extra)) {
      return false;
    }
    apply(buf->extra, buf->out, src->width, ctx);
    if (!planeWrite(dst, y, buf->out)) {
      return false;
    }
    if ((y & 31) == 0) {
      delay(1);
    }
  }
  return true;
}

static void applyBlurRow(const uint8_t *srcRow, uint8_t *dstRow, int width, void *ctx) {
  KernelCtx *kernel = (KernelCtx *)ctx;
  blurHorizontal(srcRow, dstRow, width, 1, kernel->kernel, kernel->radius);
}

static void applyBlurColumn(uint8_t **rows, int count, int width, uint8_t *out, void *ctx) {
  KernelCtx *kernel = (KernelCtx *)ctx;
  for (int x = 0; x < width; x++) {
    uint32_t sum = 0;
    for (int sample = 0; sample < count; sample++) {
      sum += (uint32_t)rows[sample][x] * kernel->kernel[sample];
    }
    out[x] = (uint8_t)(sum >> 16);
  }
}

static void applyExtremeRow(const uint8_t *srcRow, uint8_t *dstRow, int width, void *ctx) {
  ExtremeCtx *kernel = (ExtremeCtx *)ctx;
  extremeHorizontal(srcRow, dstRow, width, kernel->kernel, kernel->maximum);
}

static void applyExtremeColumn(uint8_t **rows, int count, int width, uint8_t *out, void *ctx) {
  ExtremeCtx *kernel = (ExtremeCtx *)ctx;
  for (int x = 0; x < width; x++) {
    uint8_t value = kernel->maximum ? 0 : 255;
    for (int sample = 0; sample < count; sample++) {
      uint8_t pixel = rows[sample][x];
      if (kernel->maximum) {
        if (pixel > value) {
          value = pixel;
        }
      } else if (pixel < value) {
        value = pixel;
      }
    }
    out[x] = value;
  }
}

static bool blurPlanes(Plane *src, Plane *horizontal, Plane *vertical, float sigma, SlideBuf *buf, const char *label) {
  uint16_t kernel[kKernelCap];
  int radius = buildKernel(sigma, kernel);
  KernelCtx ctx = {kernel, radius};
  if (!horizontalMap(src, horizontal, buf, applyBlurRow, &ctx)) {
    return false;
  }
  return verticalSlide(horizontal, vertical, radius, radius, true, buf, applyBlurColumn, &ctx, label);
}

static bool rectPlane(Plane *src, Plane *dst, int kernelW, int kernelH, bool maximum, SlideBuf *buf) {
  int left = (kernelH - 1) / 2;
  int right = kernelH / 2;
  ExtremeCtx ctx = {kernelW, maximum};
  if (!horizontalMap(src, dst, buf, applyExtremeRow, &ctx)) {
    return false;
  }
  return verticalSlide(dst, dst, left, right, false, buf, applyExtremeColumn, &ctx, nullptr);
}

static bool flushCardRow(CardDecode *job) {
  int slot = job->origin % job->bandRows;
  if (job->filled[slot] < job->plane->width) {
    job->ok = false;
    return false;
  }
  if (!planeWrite(job->plane, job->origin, job->band + (size_t)slot * job->plane->width)) {
    job->ok = false;
    return false;
  }
  memset(job->band + (size_t)slot * job->plane->width, 0, (size_t)job->plane->width);
  job->filled[slot] = 0;
  job->origin += 1;
  if ((job->origin & 31) == 0) {
    delay(1);
  }
  return true;
}

static bool writeFullGray(void *arg, uint16_t x, uint16_t y, uint16_t w, uint16_t h, uint8_t *data) {
  CardDecode *job = (CardDecode *)arg;
  if (!job->ok || data == nullptr) {
    return job->ok;
  }
  int width = job->plane->width;
  int height = job->plane->height;
  for (uint16_t row = 0; row < h; row++) {
    int yy = (int)y + row;
    if (yy < 0 || yy >= height) {
      continue;
    }
    if (yy < job->origin) {
      job->ok = false;
      return false;
    }
    while (yy >= job->origin + job->bandRows) {
      if (!flushCardRow(job)) {
        return false;
      }
    }
    int slot = yy % job->bandRows;
    for (uint16_t col = 0; col < w; col++) {
      int xx = (int)x + col;
      if (xx < 0 || xx >= width) {
        continue;
      }
      const uint8_t *pixel = data + ((size_t)row * w + col) * 3;
      job->band[(size_t)slot * width + xx] = (uint8_t)((pixel[0] * 30 + pixel[1] * 59 + pixel[2] * 11) / 100);
      if (job->filled[slot] < width) {
        job->filled[slot] += 1;
      }
    }
  }
  return true;
}

static void closeCard(bool *mounted, int *fdA, int *fdB, uint8_t **scratch, uint8_t **hough) {
  if (*fdA >= 0) {
    ::close(*fdA);
    *fdA = -1;
  }
  if (*fdB >= 0) {
    ::close(*fdB);
    *fdB = -1;
  }
  if (*mounted) {
    SD_MMC.remove("/grid_a.raw");
    SD_MMC.remove("/grid_b.raw");
    SD_MMC.end();
    *mounted = false;
  }
  free(*scratch);
  free(*hough);
  *scratch = nullptr;
  *hough = nullptr;
}

static bool openingPlane(Plane *mask, Plane *opened, int kernelW, int kernelH, SlideBuf *buf) {
  if (!rectPlane(mask, opened, kernelW, kernelH, false, buf)) {
    return false;
  }
  return rectPlane(opened, opened, kernelW, kernelH, true, buf);
}

// -1 pede a escala reduzida na PSRAM. Zero ou mais é o resultado em resolução cheia.
static int findTrapCellsOnCard(const uint8_t *jpeg, size_t length, GridCell *cells, int maxCells) {
  int width = 0;
  int height = 0;
  if (!jpegDimensions(jpeg, length, &width, &height) || width < 64 || height < 64 || width > 2000 || height > 1600) {
    return -1;
  }
  size_t slideBytes = (size_t)(kKernelCap + kRadiusCap + 2) * (size_t)width;
  size_t houghBytes = sizeof(uint16_t) * houghBins(width, height) + sizeof(Point) * (size_t)kPointCap * 2 + (size_t)width + 32;
  size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM);
  if (slideBytes + 8192 > largest || houghBytes + 8192 > largest) {
    Serial.printf("Grade: faixa não cabe (%u, bloco %u)\n", (unsigned)slideBytes, (unsigned)largest);
    return -1;
  }
  bool mounted = false;
  int fdA = -1;
  int fdB = -1;
  uint8_t *scratch = nullptr;
  uint8_t *hough = nullptr;
  pinMode(LORA_NSS, OUTPUT);
  digitalWrite(LORA_NSS, HIGH);
  if (!SD_MMC.setPins(SD_CLK, SD_CMD, SD_D0) || !SD_MMC.begin("/sdcard", true, false, SD_FREQ_KHZ)) {
    Serial.println("Grade: cartão indisponível, escala reduzida");
    return -1;
  }
  mounted = true;
  delay(20);
  fdA = ::open("/sdcard/grid_a.raw", O_RDWR | O_CREAT | O_TRUNC, 0666);
  fdB = ::open("/sdcard/grid_b.raw", O_RDWR | O_CREAT | O_TRUNC, 0666);
  if (fdA < 0 || fdB < 0) {
    Serial.printf("Grade: não abriu o temporário (%d)\n", errno);
    closeCard(&mounted, &fdA, &fdB, &scratch, &hough);
    return -1;
  }
  Plane planeA = {fdA, width, height};
  Plane planeB = {fdB, width, height};
  uint32_t started = millis();
  Serial.printf("Grade: foto %dx%d no cartão\n", width, height);
  const int bandRows = 48;
  uint8_t *band = (uint8_t *)gridAlloc((size_t)bandRows * (size_t)width);
  if (band == nullptr) {
    closeCard(&mounted, &fdA, &fdB, &scratch, &hough);
    return -1;
  }
  CardDecode decode = {};
  decode.jpeg = jpeg;
  decode.length = length;
  decode.plane = &planeA;
  decode.band = band;
  decode.bandRows = bandRows;
  decode.origin = 0;
  decode.ok = true;
  memset(band, 0, (size_t)bandRows * (size_t)width);
  bool decoded = esp_jpg_decode(length, JPG_SCALE_NONE, readJpeg, writeFullGray, &decode) == ESP_OK && decode.ok;
  if (decoded) {
    while (decode.origin < height) {
      if (!flushCardRow(&decode)) {
        decoded = false;
        break;
      }
    }
  }
  free(band);
  if (!decoded) {
    Serial.println("Grade: falha ao gravar o cinza, escala reduzida");
    closeCard(&mounted, &fdA, &fdB, &scratch, &hough);
    return -1;
  }

  scratch = (uint8_t *)gridAlloc(slideBytes);
  if (scratch == nullptr) {
    closeCard(&mounted, &fdA, &fdB, &scratch, &hough);
    return -1;
  }
  SlideBuf slide = {};
  slide.strip = scratch;
  slide.delayRows = scratch + (size_t)kKernelCap * (size_t)width;
  slide.out = slide.delayRows + (size_t)kRadiusCap * (size_t)width;
  slide.extra = slide.out + (size_t)width;
  slide.width = width;
  bool piped = blurPlanes(&planeA, &planeB, &planeA, 1.1f, &slide, "desfoque");
  float sigma = (float)width * 0.025f;
  if (sigma < 20.0f) {
    sigma = 20.0f;
  }
  piped = piped && blurPlanes(&planeA, &planeB, &planeB, sigma, &slide, "luz");
  if (piped) {
    for (int y = 0; y < height && piped; y++) {
      if (!planeRead(&planeA, y, slide.extra) || !planeRead(&planeB, y, slide.out)) {
        piped = false;
        break;
      }
      for (int x = 0; x < width; x++) {
        int light = slide.out[x];
        if (light < 1) {
          light = 1;
        }
        int flat = slide.extra[x] * 255 / light;
        slide.extra[x] = (uint8_t)(flat > 255 ? 255 : flat);
      }
      if (!planeWrite(&planeA, y, slide.extra)) {
        piped = false;
        break;
      }
      if ((y & 31) == 0) {
        delay(1);
      }
    }
  }
  int kernel = (int)lroundf((float)width * 15.0f / 1600.0f);
  if (kernel < 9) {
    kernel = 9;
  }
  if ((kernel & 1) == 0) {
    kernel += 1;
  }
  piped = piped && rectPlane(&planeA, &planeB, kernel, kernel, true, &slide);
  piped = piped && rectPlane(&planeB, &planeB, kernel, kernel, false, &slide);
  uint32_t hist[256];
  memset(hist, 0, sizeof(hist));
  if (piped) {
    for (int y = 0; y < height && piped; y++) {
      if (!planeRead(&planeA, y, slide.extra) || !planeRead(&planeB, y, slide.out)) {
        piped = false;
        break;
      }
      for (int x = 0; x < width; x++) {
        int closed = slide.out[x];
        int flat = slide.extra[x];
        uint8_t value = (uint8_t)(closed > flat ? closed - flat : 0);
        slide.out[x] = value;
        hist[value] += 1;
      }
      if (!planeWrite(&planeB, y, slide.out)) {
        piped = false;
        break;
      }
      if ((y & 31) == 0) {
        delay(1);
      }
    }
  }
  if (!piped) {
    Serial.println("Grade: falha no cartão, escala reduzida");
    closeCard(&mounted, &fdA, &fdB, &scratch, &hough);
    return -1;
  }
  int threshold = 0;
  {
    uint64_t sumAll = 0;
    int count = width * height;
    for (int level = 0; level < 256; level++) {
      sumAll += (uint64_t)level * hist[level];
    }
    uint64_t sumBack = 0;
    uint32_t weightBack = 0;
    double best = -1.0;
    for (int level = 0; level < 256; level++) {
      weightBack += hist[level];
      if (weightBack == 0) {
        continue;
      }
      uint32_t weightFore = (uint32_t)count - weightBack;
      if (weightFore == 0) {
        break;
      }
      sumBack += (uint64_t)level * hist[level];
      double meanBack = (double)sumBack / (double)weightBack;
      double meanFore = (double)(sumAll - sumBack) / (double)weightFore;
      double variance = (double)weightBack * (double)weightFore * (meanBack - meanFore) * (meanBack - meanFore);
      if (variance > best) {
        best = variance;
        threshold = level;
      }
    }
  }
  for (int y = 0; y < height; y++) {
    if (!planeRead(&planeB, y, slide.out)) {
      closeCard(&mounted, &fdA, &fdB, &scratch, &hough);
      return -1;
    }
    for (int x = 0; x < width; x++) {
      slide.out[x] = slide.out[x] > threshold ? 255 : 0;
    }
    if (!planeWrite(&planeA, y, slide.out)) {
      closeCard(&mounted, &fdA, &fdB, &scratch, &hough);
      return -1;
    }
    if ((y & 31) == 0) {
      delay(1);
    }
  }
  free(scratch);
  scratch = nullptr;

  uint8_t *rowBuf = nullptr;
  Point *points = nullptr;
  Point *selected = nullptr;
  uint16_t *accumulator = nullptr;
  size_t accumulatorCount = houghBins(width, height);
  int horizontalLength = (int)lroundf((float)width * 0.032f);
  if (horizontalLength < 31) {
    horizontalLength = 31;
  }
  int verticalLength = (int)lroundf((float)height * 0.042f);
  if (verticalLength < 31) {
    verticalLength = 31;
  }
  scratch = (uint8_t *)gridAlloc(slideBytes);
  if (scratch == nullptr) {
    closeCard(&mounted, &fdA, &fdB, &scratch, &hough);
    return -1;
  }
  slide.strip = scratch;
  slide.delayRows = scratch + (size_t)kKernelCap * (size_t)width;
  slide.out = slide.delayRows + (size_t)kRadiusCap * (size_t)width;
  slide.extra = slide.out + (size_t)width;
  Segment segments[kMaxSegments];
  int segmentCount = 0;
  bool opened = openingPlane(&planeA, &planeB, horizontalLength, 3, &slide);
  free(scratch);
  scratch = nullptr;
  hough = (uint8_t *)gridAlloc(houghBytes);
  if (!opened || hough == nullptr) {
    Serial.println("Grade: falha na abertura, escala reduzida");
    closeCard(&mounted, &fdA, &fdB, &scratch, &hough);
    return -1;
  }
  rowBuf = hough;
  points = (Point *)align4(rowBuf + width);
  selected = points + kPointCap;
  accumulator = (uint16_t *)align4((uint8_t *)(selected + kPointCap));
  houghSegments(nullptr, width, height, 'h', segments, &segmentCount, points, selected, accumulator, accumulatorCount, &planeB, rowBuf);
  free(hough);
  hough = nullptr;
  scratch = (uint8_t *)gridAlloc(slideBytes);
  if (scratch == nullptr) {
    closeCard(&mounted, &fdA, &fdB, &scratch, &hough);
    return -1;
  }
  slide.strip = scratch;
  slide.delayRows = scratch + (size_t)kKernelCap * (size_t)width;
  slide.out = slide.delayRows + (size_t)kRadiusCap * (size_t)width;
  slide.extra = slide.out + (size_t)width;
  opened = openingPlane(&planeA, &planeB, 3, verticalLength, &slide);
  free(scratch);
  scratch = nullptr;
  hough = (uint8_t *)gridAlloc(houghBytes);
  if (!opened || hough == nullptr) {
    closeCard(&mounted, &fdA, &fdB, &scratch, &hough);
    return -1;
  }
  rowBuf = hough;
  points = (Point *)align4(rowBuf + width);
  selected = points + kPointCap;
  accumulator = (uint16_t *)align4((uint8_t *)(selected + kPointCap));
  houghSegments(nullptr, width, height, 'v', segments, &segmentCount, points, selected, accumulator, accumulatorCount, &planeB, rowBuf);
  int found = fitCells(segments, segmentCount, width, height, width, height, cells, maxCells);
  closeCard(&mounted, &fdA, &fdB, &scratch, &hough);
  Serial.printf("Grade: %d quadrados em %lu ms\n", found, (unsigned long)(millis() - started));
  return found;
}

int findTrapCells(const uint8_t *jpeg, size_t length, GridCell *cells, int maxCells) {
  if (jpeg == nullptr || length < 32 || cells == nullptr || maxCells < 1) {
    return 0;
  }
  int fromCard = findTrapCellsOnCard(jpeg, length, cells, maxCells);
  if (fromCard >= 0) {
    return fromCard;
  }
  return findTrapCellsInRam(jpeg, length, cells, maxCells);
}

static uint8_t sampleChannel(const uint8_t *rgb, int width, int height, int x, int y, int channel) {
  if (x < 0) {
    x = 0;
  } else if (x >= width) {
    x = width - 1;
  }
  if (y < 0) {
    y = 0;
  } else if (y >= height) {
    y = height - 1;
  }
  return rgb[((size_t)y * width + x) * 3 + channel];
}

bool renderCell(const uint8_t *jpeg, size_t length, const GridCell *cell, int side, uint8_t *rgb) {
  if (jpeg == nullptr || cell == nullptr || rgb == nullptr || side < 2) {
    return false;
  }
  float minX = cell->x[0];
  float maxX = cell->x[0];
  float minY = cell->y[0];
  float maxY = cell->y[0];
  for (int corner = 1; corner < 4; corner++) {
    if (cell->x[corner] < minX) {
      minX = cell->x[corner];
    }
    if (cell->x[corner] > maxX) {
      maxX = cell->x[corner];
    }
    if (cell->y[corner] < minY) {
      minY = cell->y[corner];
    }
    if (cell->y[corner] > maxY) {
      maxY = cell->y[corner];
    }
  }
  int x0 = (int)floorf(minX);
  int y0 = (int)floorf(minY);
  int x1 = (int)ceilf(maxX);
  int y1 = (int)ceilf(maxY);
  if (x0 < 0) {
    x0 = 0;
  }
  if (y0 < 0) {
    y0 = 0;
  }
  int fullWidth = 0;
  int fullHeight = 0;
  if (!jpegDimensions(jpeg, length, &fullWidth, &fullHeight)) {
    return false;
  }
  if (x1 >= fullWidth) {
    x1 = fullWidth - 1;
  }
  if (y1 >= fullHeight) {
    y1 = fullHeight - 1;
  }
  int boxW = x1 - x0 + 1;
  int boxH = y1 - y0 + 1;
  if (boxW < 2 || boxH < 2 || boxW > 900 || boxH > 900) {
    return false;
  }
  uint8_t *box = (uint8_t *)gridAlloc((size_t)boxW * (size_t)boxH * 3);
  if (box == nullptr) {
    return false;
  }
  memset(box, 0, (size_t)boxW * (size_t)boxH * 3);
  CellWrite job = {jpeg, length, box, x0, y0, boxW, boxH};
  bool decoded = esp_jpg_decode(length, JPG_SCALE_NONE, readJpeg, writeCell, &job) == ESP_OK;
  if (!decoded) {
    free(box);
    return false;
  }
  for (int y = 0; y < side; y++) {
    float v = (float)y / (float)(side - 1);
    for (int x = 0; x < side; x++) {
      float u = (float)x / (float)(side - 1);
      float srcX = (1.0f - u) * (1.0f - v) * cell->x[0] + u * (1.0f - v) * cell->x[1] + u * v * cell->x[2] + (1.0f - u) * v * cell->x[3];
      float srcY = (1.0f - u) * (1.0f - v) * cell->y[0] + u * (1.0f - v) * cell->y[1] + u * v * cell->y[2] + (1.0f - u) * v * cell->y[3];
      float localX = srcX - (float)x0;
      float localY = srcY - (float)y0;
      int xBase = (int)floorf(localX);
      int yBase = (int)floorf(localY);
      float fx = localX - (float)xBase;
      float fy = localY - (float)yBase;
      uint8_t *dest = rgb + ((size_t)y * side + x) * 3;
      for (int channel = 0; channel < 3; channel++) {
        float top = sampleChannel(box, boxW, boxH, xBase, yBase, channel) * (1.0f - fx) +
                    sampleChannel(box, boxW, boxH, xBase + 1, yBase, channel) * fx;
        float bottom = sampleChannel(box, boxW, boxH, xBase, yBase + 1, channel) * (1.0f - fx) +
                       sampleChannel(box, boxW, boxH, xBase + 1, yBase + 1, channel) * fx;
        dest[channel] = (uint8_t)(top * (1.0f - fy) + bottom * fy + 0.5f);
      }
    }
  }
  free(box);
  return true;
}
