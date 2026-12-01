#pragma once

#include <stddef.h>
#include <stdint.h>

static const int kMaxDetections = 48;

struct Detection {
  char species[24];
  int x;
  int y;
  int width;
  int height;
  float confidence;
};

struct Inference {
  int pestCount;
  float confidence;
  bool ready;
  int boxCount;
  Detection boxes[kMaxDetections];
};

Inference classifyFrame(const uint8_t *jpeg, size_t length);

// Lê /model.tflite do cartão para a RAM. False se o arquivo não existir ou a leitura
// não chegar ao tamanho anunciado; nesse caso o arquivo e o sha gravado são apagados.
bool preloadModelFromCard();

// Fica com a posse de `bytes` (já baixados) e lê as classes em `metaJson`.
bool holdModel(uint8_t *bytes, size_t length, const char *metaJson);
