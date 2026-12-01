#pragma once

#include <stddef.h>
#include <stdint.h>

static const int kMaxGridCells = 16;

// Cantos em pixels da foto original, na ordem: superior esquerdo, superior
// direito, inferior direito, inferior esquerdo.
struct GridCell {
  int row;
  int col;
  float x[4];
  float y[4];
};

// Acha os quadrados da cartela. Devolve quantos couberam em `cells` (0 se a
// grade não aparecer). As coordenadas já estão na resolução da foto.
int findTrapCells(const uint8_t *jpeg, size_t length, GridCell *cells, int maxCells);

// Endireita um quadrado para um bitmap RGB de `side`×`side`, no mesmo
// ordenamento de canais que o decodificador JPEG entrega.
bool renderCell(const uint8_t *jpeg, size_t length, const GridCell *cell, int side, uint8_t *rgb);
