#include "inference.h"

#include "grid.h"

#include <Arduino.h>
#include <Preferences.h>
#include <SD_MMC.h>
#include <esp_heap_caps.h>
#include <img_converters.h>

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "config.h"

#if FW_MODE_INFER

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

static const int kWindow = 160;
static const int kMaxClasses = 8;
static const int kArenaBytes = 1024 * 1024;

static uint8_t *modelBytes = nullptr;
static uint8_t *arena = nullptr;
static tflite::MicroInterpreter *interpreter = nullptr;
static tflite::MicroMutableOpResolver<32> resolver;
static bool resolverReady = false;
static int classCount = 0;
static char classNames[kMaxClasses][24];
static int scanWindow = 160;
static int scanStride = 64;
static float scoreThreshold = 0.6f;

static bool mountCard() {
  pinMode(LORA_NSS, OUTPUT);
  digitalWrite(LORA_NSS, HIGH);
  return SD_MMC.setPins(SD_CLK, SD_CMD, SD_D0) && SD_MMC.begin("/sdcard", true, false, SD_FREQ_KHZ);
}

static void discardModelFiles() {
  SD_MMC.remove("/model.tflite");
  SD_MMC.remove("/model.json");
  Preferences prefs;
  prefs.begin("smarttrap", false);
  prefs.remove("sha");
  prefs.end();
  Serial.println("Modelo: arquivo do cartão descartado");
}

// O buffer do fread pode cair na PSRAM, e o DMA do SD para depois de 48 KB.
// Um bloco de 512 na RAM interna, via read(), evita esse caminho.
static bool readFully(const char *path, uint8_t *dest, size_t length) {
  int fd = ::open(path, O_RDONLY);
  if (fd < 0) {
    Serial.printf("Modelo: não abriu %s (%d)\n", path, errno);
    return false;
  }
  alignas(16) static uint8_t block[512];
  size_t got = 0;
  int stalls = 0;
  while (got < length) {
    size_t ask = length - got;
    if (ask > sizeof(block)) {
      ask = sizeof(block);
    }
    int n = ::read(fd, block, ask);
    if (n <= 0) {
      if (stalls < 4 && ::lseek(fd, (off_t)got, SEEK_SET) >= 0) {
        stalls += 1;
        delay(10);
        continue;
      }
      Serial.printf("Modelo: leitura incompleta (%u/%u, errno %d)\n", (unsigned)got, (unsigned)length, errno);
      break;
    }
    memcpy(dest + got, block, (size_t)n);
    got += (size_t)n;
    stalls = 0;
  }
  ::close(fd);
  return got == length;
}

enum ModelRead { kModelReadOk, kModelReadNoMem, kModelReadShort };

static ModelRead tryReadTflite() {
  struct stat st;
  if (stat("/sdcard/model.tflite", &st) != 0) {
    return kModelReadShort;
  }
  size_t length = (size_t)st.st_size;
  if (length < 32 || length > 1500 * 1024) {
    Serial.printf("Modelo: tamanho inesperado (%u)\n", (unsigned)length);
    return kModelReadShort;
  }
  uint8_t *buf = (uint8_t *)heap_caps_malloc(length, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (buf == nullptr) {
    buf = (uint8_t *)malloc(length);
  }
  if (buf == nullptr) {
    Serial.println("Modelo: sem memória");
    return kModelReadNoMem;
  }
  if (!readFully("/sdcard/model.tflite", buf, length)) {
    free(buf);
    return kModelReadShort;
  }
  if (modelBytes != nullptr && modelBytes != buf) {
    free(modelBytes);
  }
  modelBytes = buf;
  return kModelReadOk;
}

static int jsonIntField(const String &body, const char *key, int fallback) {
  String needle = String("\"") + key + "\"";
  int at = body.indexOf(needle);
  if (at < 0) {
    return fallback;
  }
  at = body.indexOf(':', at + needle.length());
  if (at < 0) {
    return fallback;
  }
  return body.substring(at + 1).toInt();
}

static float jsonFloatField(const String &body, const char *key, float fallback) {
  String needle = String("\"") + key + "\"";
  int at = body.indexOf(needle);
  if (at < 0) {
    return fallback;
  }
  at = body.indexOf(':', at + needle.length());
  if (at < 0) {
    return fallback;
  }
  return body.substring(at + 1).toFloat();
}

static void readClasses(const String &body) {
  classCount = 0;
  int at = body.indexOf("\"classes\"");
  if (at < 0) {
    return;
  }
  at = body.indexOf('[', at);
  if (at < 0) {
    return;
  }
  while (classCount < kMaxClasses) {
    int open = body.indexOf('"', at + 1);
    if (open < 0) {
      break;
    }
    int close = body.indexOf('"', open + 1);
    if (close < 0 || close - open > 24) {
      break;
    }
    int colon = body.indexOf(':', at + 1);
    if (colon >= 0 && colon < open) {
      break;
    }
    memset(classNames[classCount], 0, sizeof(classNames[classCount]));
    body.substring(open + 1, close).toCharArray(classNames[classCount], sizeof(classNames[classCount]));
    classCount += 1;
    at = close;
    int comma = body.indexOf(',', close);
    int end = body.indexOf(']', close);
    if (end >= 0 && (comma < 0 || end < comma)) {
      break;
    }
  }
}

static void parseMetaString(const String &json) {
  scanWindow = jsonIntField(json, "window", 160);
  scanStride = jsonIntField(json, "stride", 64);
  scoreThreshold = jsonFloatField(json, "threshold", 0.6f);
  readClasses(json);
}

bool preloadModelFromCard() {
  if (modelBytes != nullptr) {
    return true;
  }
  if (!mountCard()) {
    Serial.println("Modelo: cartão indisponível");
    return false;
  }
  if (!SD_MMC.exists("/model.tflite") || !SD_MMC.exists("/model.json")) {
    SD_MMC.end();
    Serial.println("Modelo: /model.tflite ausente");
    return false;
  }
  File meta = SD_MMC.open("/model.json", FILE_READ);
  String json = meta ? meta.readString() : String();
  if (meta) {
    meta.close();
  }
  parseMetaString(json);

  ModelRead result = kModelReadShort;
  for (int attempt = 0; attempt < 2 && result != kModelReadOk; attempt++) {
    if (attempt > 0) {
      SD_MMC.end();
      delay(50);
      if (!mountCard()) {
        result = kModelReadShort;
        break;
      }
    }
    result = tryReadTflite();
  }
  if (result == kModelReadShort && SD_MMC.cardType() != CARD_NONE) {
    discardModelFiles();
  }
  if (SD_MMC.cardType() != CARD_NONE) {
    SD_MMC.end();
  }
  return result == kModelReadOk;
}

void releaseHeldModel() {
  if (interpreter != nullptr || modelBytes == nullptr) {
    return;
  }
  free(modelBytes);
  modelBytes = nullptr;
  Serial.println("Modelo: memória liberada para a grade");
}

bool holdModel(uint8_t *bytes, size_t length, const char *metaJson) {
  if (bytes == nullptr || length < 32) {
    free(bytes);
    return false;
  }
  if (modelBytes != nullptr && modelBytes != bytes) {
    free(modelBytes);
  }
  modelBytes = bytes;
  if (metaJson != nullptr) {
    parseMetaString(String(metaJson));
  }
  return true;
}

static bool loadModel() {
  if (interpreter != nullptr) {
    return true;
  }
  if (modelBytes == nullptr && !preloadModelFromCard()) {
    return false;
  }
  if (scanWindow != kWindow || scanStride < 1) {
    Serial.println("Modelo: janela diferente de 160");
    return false;
  }

  const tflite::Model *model = tflite::GetModel(modelBytes);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Modelo: schema incompatível");
    return false;
  }
  if (!resolverReady) {
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddAdd();
    resolver.AddMul();
    resolver.AddPad();
    resolver.AddMean();
    resolver.AddReshape();
    resolver.AddLogistic();
    resolver.AddSoftmax();
    resolver.AddQuantize();
    resolver.AddDequantize();
    resolver.AddAveragePool2D();
    resolver.AddMaxPool2D();
    resolver.AddFullyConnected();
    resolver.AddConcatenation();
    resolver.AddRelu();
    resolver.AddRelu6();
    resolver.AddResizeNearestNeighbor();
    resolver.AddTranspose();
    resolver.AddStridedSlice();
    resolver.AddPack();
    resolver.AddShape();
    resolver.AddExpandDims();
    resolver.AddSqueeze();
    resolver.AddCast();
    resolver.AddSlice();
    resolver.AddGather();
    resolver.AddSub();
    resolver.AddLeakyRelu();
    resolverReady = true;
  }
  arena = (uint8_t *)heap_caps_aligned_alloc(16, kArenaBytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (arena == nullptr) {
    arena = (uint8_t *)heap_caps_aligned_alloc(16, kArenaBytes, MALLOC_CAP_8BIT);
  }
  if (arena == nullptr) {
    Serial.println("Modelo: sem arena");
    return false;
  }
  static tflite::MicroInterpreter staticInterpreter(model, resolver, arena, kArenaBytes);
  interpreter = &staticInterpreter;
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("Modelo: AllocateTensors falhou");
    interpreter = nullptr;
    return false;
  }
  TfLiteTensor *input = interpreter->input(0);
  if (input->dims->size != 4 || input->dims->data[1] != kWindow || input->dims->data[2] != kWindow) {
    Serial.println("Modelo: entrada diferente de 160x160");
    interpreter = nullptr;
    return false;
  }
  Serial.printf("Modelo carregado, %d classes\n", classCount);
  return true;
}

static int originCount(int length) {
  if (length <= kWindow) {
    return 1;
  }
  int count = 0;
  int last = -1;
  for (int at = 0; at <= length - kWindow; at += scanStride) {
    count += 1;
    last = at;
  }
  if (last != length - kWindow) {
    count += 1;
  }
  return count;
}

static int originAt(int length, int index) {
  if (length <= kWindow) {
    return 0;
  }
  int at = index * scanStride;
  int last = length - kWindow;
  return at > last ? last : at;
}

static void quantizeInput(TfLiteTensor *input, const uint8_t *rgb) {
  const int channels = input->dims->data[3];
  const float scale = input->params.scale == 0.0f ? 1.0f : input->params.scale;
  const int zero = input->params.zero_point;
  for (int y = 0; y < kWindow; y++) {
    for (int x = 0; x < kWindow; x++) {
      const uint8_t *pixel = rgb + (y * kWindow + x) * 3;
      for (int channel = 0; channel < channels; channel++) {
        uint8_t value = pixel[channel];
        if (channels == 1) {
          value = (uint8_t)((pixel[0] * 30 + pixel[1] * 59 + pixel[2] * 11) / 100);
        }
        int quantized = (int)(value / 255.0f / scale + 0.5f) + zero;
        if (quantized < -128) {
          quantized = -128;
        }
        if (quantized > 127) {
          quantized = 127;
        }
        int index = (y * kWindow + x) * channels + channel;
        if (input->type == kTfLiteInt8) {
          input->data.int8[index] = (int8_t)quantized;
        } else if (input->type == kTfLiteUInt8) {
          input->data.uint8[index] = (uint8_t)(quantized + 128);
        } else if (input->type == kTfLiteFloat32) {
          input->data.f[index] = value / 255.0f;
        }
      }
    }
  }
}

static float outputScore(const TfLiteTensor *output, int index) {
  if (output->type == kTfLiteFloat32) {
    return output->data.f[index];
  }
  if (output->type == kTfLiteInt8) {
    return (output->data.int8[index] - output->params.zero_point) * output->params.scale;
  }
  if (output->type == kTfLiteUInt8) {
    return (output->data.uint8[index] - output->params.zero_point) * output->params.scale;
  }
  return 0.0f;
}

static void remember(Inference *result, const Detection &found) {
  if (result->boxCount < kMaxDetections) {
    result->boxes[result->boxCount] = found;
    result->boxCount += 1;
    return;
  }
  int weakest = 0;
  for (int index = 1; index < result->boxCount; index++) {
    if (result->boxes[index].confidence < result->boxes[weakest].confidence) {
      weakest = index;
    }
  }
  if (found.confidence > result->boxes[weakest].confidence) {
    result->boxes[weakest] = found;
  }
}

static const int kGridCap = 40;

static int tensorDim(const TfLiteTensor *tensor, int index) {
  if (tensor->dims == nullptr || index < 0 || index >= tensor->dims->size) {
    return 1;
  }
  int value = tensor->dims->data[index];
  return value > 0 ? value : 1;
}

static bool channelCountMatches(int channels) {
  return classCount > 0 && (channels == classCount || channels == classCount + 1);
}

static float outputAt(const TfLiteTensor *output, bool nchw, int row, int col, int channel, int gridH, int gridW, int channels) {
  int index = nchw ? (channel * gridH + row) * gridW + col : (row * gridW + col) * channels + channel;
  return outputScore(output, index);
}

static void rememberSpecies(Inference *result, int ox, int oy, int col, int row, int cols, int rows, int cellW, int cellH, int speciesIndex, float confidence) {
  Detection found = {};
  if (speciesIndex >= 0 && speciesIndex < classCount) {
    strncpy(found.species, classNames[speciesIndex], sizeof(found.species) - 1);
  }
  found.x = ox + col * cellW;
  found.y = oy + row * cellH;
  found.width = cols * cellW > 0 ? cols * cellW : 1;
  found.height = rows * cellH > 0 ? rows * cellH : 1;
  found.confidence = confidence;
  remember(result, found);
}

static void considerWindow(Inference *result, const uint8_t *rgb, int ox, int oy) {
  TfLiteTensor *input = interpreter->input(0);
  TfLiteTensor *output = interpreter->output(0);
  quantizeInput(input, rgb);
  if (interpreter->Invoke() != kTfLiteOk) {
    return;
  }
  int gridH = 1;
  int gridW = 1;
  int channels = 1;
  bool nchw = false;
  if (output->dims->size >= 3) {
    int last = tensorDim(output, output->dims->size - 1);
    int middle = tensorDim(output, output->dims->size - 2);
    int leading = tensorDim(output, output->dims->size - 3);
    if (channelCountMatches(last)) {
      gridH = leading;
      gridW = middle;
      channels = last;
    } else if (channelCountMatches(leading)) {
      nchw = true;
      channels = leading;
      gridH = middle;
      gridW = last;
    } else if (output->dims->size == 4) {
      gridH = tensorDim(output, 1);
      gridW = tensorDim(output, 2);
      channels = tensorDim(output, 3);
    } else {
      gridH = tensorDim(output, 1);
      gridW = tensorDim(output, 2);
    }
  }
  if (gridH < 1 || gridW < 1 || channels < 1) {
    return;
  }
  int channelOffset = 0;
  int species = channels;
  if (classCount > 0 && channels == classCount + 1) {
    channelOffset = 1;
    species = classCount;
  } else if (classCount > 0 && channels > classCount) {
    species = classCount;
  }
  if (species > kMaxClasses) {
    species = kMaxClasses;
  }
  if (species < 1) {
    return;
  }
  const int cellW = kWindow / gridW > 0 ? kWindow / gridW : 1;
  const int cellH = kWindow / gridH > 0 ? kWindow / gridH : 1;
  if (gridW > kGridCap || gridH > kGridCap) {
    for (int row = 0; row < gridH; row++) {
      for (int col = 0; col < gridW; col++) {
        for (int speciesIndex = 0; speciesIndex < species; speciesIndex++) {
          float score = outputAt(output, nchw, row, col, channelOffset + speciesIndex, gridH, gridW, channels);
          if (score < scoreThreshold) {
            continue;
          }
          rememberSpecies(result, ox, oy, col, row, 1, 1, cellW, cellH, speciesIndex, score);
        }
      }
    }
    return;
  }

  static uint8_t seen[kGridCap * kGridCap];
  static uint16_t pending[kGridCap * kGridCap];
  for (int speciesIndex = 0; speciesIndex < species; speciesIndex++) {
    int channel = channelOffset + speciesIndex;
    memset(seen, 0, (size_t)gridH * gridW);
    for (int row = 0; row < gridH; row++) {
      for (int col = 0; col < gridW; col++) {
        int origin = row * gridW + col;
        if (seen[origin]) {
          continue;
        }
        float score = outputAt(output, nchw, row, col, channel, gridH, gridW, channels);
        if (score < scoreThreshold) {
          continue;
        }
        int top = 0;
        pending[top++] = (uint16_t)((row << 8) | col);
        seen[origin] = 1;
        int col0 = col;
        int col1 = col;
        int row0 = row;
        int row1 = row;
        float best = score;
        while (top > 0) {
          uint16_t packed = pending[--top];
          int crow = packed >> 8;
          int ccol = packed & 0xff;
          for (int dr = -1; dr <= 1; dr++) {
            for (int dc = -1; dc <= 1; dc++) {
              if (dr == 0 && dc == 0) {
                continue;
              }
              int nrow = crow + dr;
              int ncol = ccol + dc;
              if (nrow < 0 || ncol < 0 || nrow >= gridH || ncol >= gridW) {
                continue;
              }
              int flat = nrow * gridW + ncol;
              if (seen[flat]) {
                continue;
              }
              float neighbor = outputAt(output, nchw, nrow, ncol, channel, gridH, gridW, channels);
              if (neighbor < scoreThreshold) {
                continue;
              }
              seen[flat] = 1;
              pending[top++] = (uint16_t)((nrow << 8) | ncol);
              if (ncol < col0) {
                col0 = ncol;
              }
              if (ncol > col1) {
                col1 = ncol;
              }
              if (nrow < row0) {
                row0 = nrow;
              }
              if (nrow > row1) {
                row1 = nrow;
              }
              if (neighbor > best) {
                best = neighbor;
              }
            }
          }
        }
        rememberSpecies(result, ox, oy, col0, row0, col1 - col0 + 1, row1 - row0 + 1, cellW, cellH, speciesIndex, best);
      }
    }
  }
}

static void mergeBoxes(Inference *result) {
  bool drop[kMaxDetections] = {};
  for (int i = 0; i < result->boxCount; i++) {
    if (drop[i]) {
      continue;
    }
    for (int j = i + 1; j < result->boxCount; j++) {
      if (drop[j] || strcmp(result->boxes[i].species, result->boxes[j].species) != 0) {
        continue;
      }
      int dx = (result->boxes[i].x + result->boxes[i].width / 2) - (result->boxes[j].x + result->boxes[j].width / 2);
      int dy = (result->boxes[i].y + result->boxes[i].height / 2) - (result->boxes[j].y + result->boxes[j].height / 2);
      if (dx < 0) {
        dx = -dx;
      }
      if (dy < 0) {
        dy = -dy;
      }
      if (dx > 8 || dy > 8) {
        continue;
      }
      int loser = result->boxes[i].confidence >= result->boxes[j].confidence ? j : i;
      drop[loser] = true;
      if (loser == i) {
        break;
      }
    }
  }
  int kept = 0;
  float lowest = 1.0f;
  for (int index = 0; index < result->boxCount; index++) {
    if (drop[index]) {
      continue;
    }
    result->boxes[kept] = result->boxes[index];
    if (result->boxes[kept].confidence < lowest) {
      lowest = result->boxes[kept].confidence;
    }
    kept += 1;
  }
  result->boxCount = kept;
  result->pestCount = kept;
  result->confidence = kept == 0 ? -1.0f : lowest;
}

struct JpegJob {
  const uint8_t *jpeg;
  size_t length;
  uint8_t *rgb;
  int width;
  int row0;
  int row1;
};

static size_t readJpeg(void *arg, size_t index, uint8_t *buf, size_t len) {
  JpegJob *job = (JpegJob *)arg;
  if (index >= job->length) {
    return 0;
  }
  if (index + len > job->length) {
    len = job->length - index;
  }
  // O decodificador passa buf nulo para apenas avançar no arquivo.
  if (buf != nullptr) {
    memcpy(buf, job->jpeg + index, len);
  }
  return len;
}

static bool writeJpeg(void *arg, uint16_t x, uint16_t y, uint16_t w, uint16_t h, uint8_t *data) {
  // A primeira chamada só informa a largura e a altura, com data nulo.
  if (data == nullptr) {
    return true;
  }
  JpegJob *job = (JpegJob *)arg;
  if (job->rgb == nullptr || w == 0 || h == 0) {
    return true;
  }
  for (uint16_t row = 0; row < h; row++) {
    int yy = y + row;
    if (yy < job->row0 || yy >= job->row1 || x >= job->width) {
      continue;
    }
    int copy = w;
    if (x + copy > job->width) {
      copy = job->width - x;
    }
    memcpy(job->rgb + ((yy - job->row0) * job->width + x) * 3, data + row * w * 3, copy * 3);
  }
  return true;
}

static bool jpegSize(const uint8_t *jpeg, size_t length, int *width, int *height) {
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
    uint16_t segment = (jpeg[at + 2] << 8) | jpeg[at + 3];
    if (segment < 2) {
      return false;
    }
    if (marker == 0xC0 || marker == 0xC2) {
      *height = (jpeg[at + 5] << 8) | jpeg[at + 6];
      *width = (jpeg[at + 7] << 8) | jpeg[at + 8];
      return *width >= kWindow && *height >= kWindow;
    }
    at += 2 + segment;
  }
  return false;
}

static void copyWindow(const uint8_t *rgb, int imageWidth, int ox, int localY, uint8_t *window) {
  for (int row = 0; row < kWindow; row++) {
    memcpy(window + row * kWindow * 3, rgb + ((localY + row) * imageWidth + ox) * 3, kWindow * 3);
  }
}

static bool decodeInto(JpegJob *job) {
  return esp_jpg_decode(job->length, JPG_SCALE_NONE, readJpeg, writeJpeg, job) == ESP_OK;
}

static void scanPhoto(Inference *result, const uint8_t *jpeg, size_t length, int width, int height) {
  size_t fullBytes = (size_t)width * (size_t)height * 3;
  uint8_t *full = (uint8_t *)heap_caps_malloc(fullBytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (full != nullptr) {
    JpegJob job{jpeg, length, full, width, 0, height};
    if (decodeInto(&job)) {
      const int rows = originCount(height);
      const int cols = originCount(width);
      uint8_t *window = (uint8_t *)heap_caps_malloc(kWindow * kWindow * 3, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
      if (window == nullptr) {
        window = (uint8_t *)malloc(kWindow * kWindow * 3);
      }
      if (window != nullptr) {
        for (int yIndex = 0; yIndex < rows; yIndex++) {
          int oy = originAt(height, yIndex);
          for (int xIndex = 0; xIndex < cols; xIndex++) {
            int ox = originAt(width, xIndex);
            copyWindow(full, width, ox, oy, window);
            considerWindow(result, window, ox, oy);
            delay(1);
          }
        }
        free(window);
        heap_caps_free(full);
        return;
      }
    }
    heap_caps_free(full);
  }

  uint8_t *bandWindow = (uint8_t *)heap_caps_malloc(kWindow * kWindow * 3, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (bandWindow == nullptr) {
    bandWindow = (uint8_t *)malloc(kWindow * kWindow * 3);
  }
  if (bandWindow == nullptr) {
    Serial.println("Inferência: sem memória para a janela");
    return;
  }
  const int rows = originCount(height);
  const int cols = originCount(width);
  size_t bandBytes = (size_t)width * kWindow * 3;
  uint8_t *band = (uint8_t *)heap_caps_malloc(bandBytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (band == nullptr) {
    band = (uint8_t *)malloc(bandBytes);
  }
  if (band == nullptr) {
    free(bandWindow);
    Serial.println("Inferência: sem faixa RGB");
    return;
  }
  for (int yIndex = 0; yIndex < rows; yIndex++) {
    int oy = originAt(height, yIndex);
    memset(band, 0, bandBytes);
    JpegJob job{jpeg, length, band, width, oy, oy + kWindow};
    if (!decodeInto(&job)) {
      continue;
    }
    for (int xIndex = 0; xIndex < cols; xIndex++) {
      int ox = originAt(width, xIndex);
      copyWindow(band, width, ox, 0, bandWindow);
      considerWindow(result, bandWindow, ox, oy);
      delay(1);
    }
  }
  free(band);
  free(bandWindow);
}

static void classifyCells(Inference *result, const uint8_t *jpeg, size_t length, const GridCell *cells, int count) {
  uint8_t *window = (uint8_t *)heap_caps_malloc(kWindow * kWindow * 3, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (window == nullptr) {
    window = (uint8_t *)malloc(kWindow * kWindow * 3);
  }
  if (window == nullptr) {
    Serial.println("Inferência: sem memória para o quadrado");
    return;
  }
  for (int index = 0; index < count; index++) {
    if (!renderCell(jpeg, length, &cells[index], kWindow, window)) {
      Serial.printf("Quadrado %d,%d não coube na memória\n", cells[index].row, cells[index].col);
      continue;
    }
    float minX = cells[index].x[0];
    float maxX = cells[index].x[0];
    float minY = cells[index].y[0];
    float maxY = cells[index].y[0];
    for (int corner = 1; corner < 4; corner++) {
      if (cells[index].x[corner] < minX) {
        minX = cells[index].x[corner];
      }
      if (cells[index].x[corner] > maxX) {
        maxX = cells[index].x[corner];
      }
      if (cells[index].y[corner] < minY) {
        minY = cells[index].y[corner];
      }
      if (cells[index].y[corner] > maxY) {
        maxY = cells[index].y[corner];
      }
    }
    int before = result->boxCount;
    considerWindow(result, window, 0, 0);
    float scaleX = (maxX - minX) / (float)kWindow;
    float scaleY = (maxY - minY) / (float)kWindow;
    for (int box = before; box < result->boxCount; box++) {
      result->boxes[box].x = (int)(minX + result->boxes[box].x * scaleX);
      result->boxes[box].y = (int)(minY + result->boxes[box].y * scaleY);
      int boxWidth = (int)(result->boxes[box].width * scaleX);
      int boxHeight = (int)(result->boxes[box].height * scaleY);
      result->boxes[box].width = boxWidth > 1 ? boxWidth : 1;
      result->boxes[box].height = boxHeight > 1 ? boxHeight : 1;
    }
    delay(1);
  }
  free(window);
}

Inference classifyKnown(const uint8_t *jpeg, size_t length, const GridCell *cells, int count) {
  Inference result = {};
  result.confidence = -1.0f;
  if (!loadModel()) {
    return result;
  }
  int width = 0;
  int height = 0;
  if (!jpegSize(jpeg, length, &width, &height)) {
    Serial.println("Inferência: JPEG sem tamanho");
    return result;
  }
  if (count > 0 && cells != nullptr) {
    Serial.printf("Inferência: %d quadrados da grade\n", count);
    classifyCells(&result, jpeg, length, cells, count);
  } else {
    Serial.println("Inferência: grade ausente, varredura da foto");
    scanPhoto(&result, jpeg, length, width, height);
  }
  mergeBoxes(&result);
  result.ready = true;
  Serial.printf("Inferência: %d pragas\n", result.pestCount);
  return result;
}

Inference classifyFrame(const uint8_t *jpeg, size_t length) {
  GridCell cells[kMaxGridCells];
  int found = findTrapCells(jpeg, length, cells, kMaxGridCells);
  return classifyKnown(jpeg, length, cells, found);
}

#else

// Trabalho futuro: a classificação na placa. Neste build a placa só envia a foto.

Inference classifyKnown(const uint8_t *jpeg, size_t length, const GridCell *cells, int count) {
  (void)jpeg;
  (void)length;
  (void)cells;
  (void)count;
  Inference result = {};
  result.confidence = -1.0f;
  return result;
}

Inference classifyFrame(const uint8_t *jpeg, size_t length) {
  (void)jpeg;
  (void)length;
  Inference result = {};
  result.confidence = -1.0f;
  return result;
}

bool preloadModelFromCard() {
  return false;
}

bool holdModel(uint8_t *bytes, size_t length, const char *metaJson) {
  (void)length;
  (void)metaJson;
  free(bytes);
  return false;
}

void releaseHeldModel() {}

#endif
