# Estructura de Datos y Tensores en C++

Implementación desde cero en C++17 de estructuras de datos y una clase `Tensor` multidimensional (rangos $0$ a $N$) sin dependencias externas. El proyecto está orientado a comprender la gestión contigua de memoria, la localidad de caché y los fundamentos de álgebra lineal detrás de los motores de cálculo numérico.

## Decisiones de diseño

* **Almacenamiento contiguo (*row-major*):** Los elementos se almacenan en un único `std::vector<double>` plano para maximizar la localidad de caché, acompañados de su vector de dimensiones (`shape_`).
* **Soporte de casos borde:** Manejo explícito de escalares de rango 0 (`shape = {}`), tensores con dimensiones nulas (`0`) y detección preventiva de desbordamiento entero (`std::overflow_error`) al calcular la capacidad total.
* **Validación estricta:** Comprobación de rango, dimensiones y límites de índice en tiempo de ejecución mediante excepciones de la librería estándar (`std::invalid_argument`, `std::out_of_range`, `std::overflow_error`).

## Funcionalidades

- [x] Construcción con validación de forma y capacidad (`shape`, `data`, `rank`, `numel`, `dimension`)
- [x] Indexación multidimensional de lectura y escritura (`at`)
- [x] Reducción total (`sum`) y producto escalar de vectores (`dot`)
- [x] Operaciones aritméticas elemento a elemento (`+`, `-`, `*`)
- [x] Multiplicación matricial 2D (`matmul`)
- [ ] Precalculo y caché de `strides_` en el constructor
- [ ] Operaciones de cambio de forma (`reshape`, `transpose`)
- [ ] Soporte de *broadcasting* en operaciones binarias

## Compilación y pruebas

Requiere un compilador compatible con **C++17** (`g++` o `clang++`). El archivo incluye una batería de pruebas unitarias basadas en `assert`.

```bash
g++ -std=c++17 -O2 -Wall -Wextra tensor.cpp -o tensor.exe
./tensor.exe
