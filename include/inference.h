#pragma once

#include <stddef.h>
#include <stdint.h>

#include "grid.h"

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

// Classifica com os quadrados já encontrados. `count` 0 varre a foto inteira.
Inference classifyKnown(const uint8_t *jpeg, size_t length, const GridCell *cells, int count);

// Lê /model.tflite do cartão para a RAM. False se o arquivo não existir ou a leitura
// não chegar ao tamanho anunciado; nesse caso o arquivo e o sha gravado são apagados.
bool preloadModelFromCard();

// Fica com a posse de `bytes` (já baixados) e lê as classes em `metaJson`.
bool holdModel(uint8_t *bytes, size_t length, const char *metaJson);

// Devolve a PSRAM do arquivo do modelo enquanto o interpretador ainda não existe.
// A grade precisa de três buffers grandes; o arquivo é lido de novo na classificação.
void releaseHeldModel();
