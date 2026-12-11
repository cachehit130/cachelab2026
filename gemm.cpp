/*
请注意，你的代码不能出现任何 int/short/char/float/double/auto 等局部变量/函数传参，我们仅允许使用 reg 定义的寄存器变量。
其中 reg 等价于一个 int。

你不能自己申请额外的内存，即不能使用 new/malloc，作为补偿我们传入了一段 buffer，大小为 BUFFER_SIZE = 64，你可以视情况使用。

我们的数组按照 A, B, C, buffer 的顺序在内存上连续紧密排列，且 &A = 0x30000000（这是模拟的设定，不是 A 的真实地址）

如果你需要以更自由的方式访问内存，你可以以相对 A 的方式访问，比如 A[100]，用 *(0x30000000) 是无法访问到的。

如果你有定义常量的需求（更严谨的说法是，你想定义的是汇编层面的立即数，不应该占用寄存器），请参考下面这种方式使用宏定义来完成。
*/

#include "cachelab.h"

#define m case0_m
#define n case0_n
#define p case0_p

// 我们用这个 2*2*2 的矩阵乘法来演示寄存器是怎么被分配的
void gemm_case0(ptr_reg A, ptr_reg B, ptr_reg C, ptr_reg buffer)
{ // allocate 0 1 2 3
  for (reg i = 0; i < m; ++i)
  { // allocate 4
    for (reg j = 0; j < p; ++j)
    {               // allocate 5
      reg tmpc = 0; // allocate 6
      for (reg k = 0; k < n; ++k)
      {                          // allocate 7
        reg tmpa = A[i * n + k]; // allocate 8
        reg tmpb = B[k * p + j]; // allocate 9
        tmpc += tmpa * tmpb;
      } // free 9 8
      // free 7
      C[i * p + j] = tmpc;
    } // free 6
    // free 5
  }
  // free 4
} // free 3 2 1 0

#undef m
#undef n
#undef p

// All kernels implement ordinary cubic matrix multiplication.
// A and B are read only; C is written once per element; buffer is unused.

void gemm_case1(ptr_reg A, ptr_reg B, ptr_reg C, ptr_reg buffer)
{
  // Keep a 6 x 4 output tile in registers for the entire reduction.
  // Peak: 4 pointers + 3 indices + 24 sums + 4 inputs + 1 scalar
  // = 36 registers. Arithmetic temporaries follow the supplied reg API.
  for (reg i = 0; i < 16; i += 6)
  {
    for (reg j = 0; j < 16; j += 4)
    {
      reg sums[6][4]; // reg default construction initializes each sum to zero.
      for (reg k = 0; k < 16; ++k)
      {
        reg b[4];
        b[0] = B[k * 16 + j];
        b[1] = B[k * 16 + j + 1];
        b[2] = B[k * 16 + j + 2];
        b[3] = B[k * 16 + j + 3];
        reg a;
        a = A[i * 16 + k];
        sums[0][0] += a * b[0];
        sums[0][1] += a * b[1];
        sums[0][2] += a * b[2];
        sums[0][3] += a * b[3];
        a = A[(i + 1) * 16 + k];
        sums[1][0] += a * b[0];
        sums[1][1] += a * b[1];
        sums[1][2] += a * b[2];
        sums[1][3] += a * b[3];
        a = A[(i + 2) * 16 + k];
        sums[2][0] += a * b[0];
        sums[2][1] += a * b[1];
        sums[2][2] += a * b[2];
        sums[2][3] += a * b[3];
        a = A[(i + 3) * 16 + k];
        sums[3][0] += a * b[0];
        sums[3][1] += a * b[1];
        sums[3][2] += a * b[2];
        sums[3][3] += a * b[3];
        if (i + 4 < 16)
        {
          a = A[(i + 4) * 16 + k];
          sums[4][0] += a * b[0];
          sums[4][1] += a * b[1];
          sums[4][2] += a * b[2];
          sums[4][3] += a * b[3];
        }
        if (i + 5 < 16)
        {
          a = A[(i + 5) * 16 + k];
          sums[5][0] += a * b[0];
          sums[5][1] += a * b[1];
          sums[5][2] += a * b[2];
          sums[5][3] += a * b[3];
        }
      }
      // The reduction inputs and k have left scope before the store-loop indices exist.
      for (reg row = 0; row < 6 && i + row < 16; ++row)
        for (reg col = 0; col < 4 && j + col < 16; ++col)
          C[(i + row) * 16 + j + col] = sums[row][col];
    }
  }
}

void gemm_case2(ptr_reg A, ptr_reg B, ptr_reg C, ptr_reg buffer)
{
  // Keep a 4 x 4 output tile in registers for the entire reduction.
  // Peak: 4 pointers + 3 indices + 16 sums + 8 inputs + 1 scalar
  // = 32 registers. Arithmetic temporaries follow the supplied reg API.
  for (reg i = 0; i < 32; i += 4)
  {
    for (reg j = 0; j < 32; j += 4)
    {
      reg sums[4][4]; // reg default construction initializes each sum to zero.
      for (reg k = 0; k < 32; k += 2)
      {
        reg a[4][2];
        a[0][0] = A[i * 32 + k];
        a[0][1] = A[i * 32 + k + 1];
        a[1][0] = A[(i + 1) * 32 + k];
        a[1][1] = A[(i + 1) * 32 + k + 1];
        a[2][0] = A[(i + 2) * 32 + k];
        a[2][1] = A[(i + 2) * 32 + k + 1];
        a[3][0] = A[(i + 3) * 32 + k];
        a[3][1] = A[(i + 3) * 32 + k + 1];
        reg b;
        b = B[k * 32 + j];
        sums[0][0] += a[0][0] * b;
        sums[1][0] += a[1][0] * b;
        sums[2][0] += a[2][0] * b;
        sums[3][0] += a[3][0] * b;
        b = B[k * 32 + j + 1];
        sums[0][1] += a[0][0] * b;
        sums[1][1] += a[1][0] * b;
        sums[2][1] += a[2][0] * b;
        sums[3][1] += a[3][0] * b;
        b = B[k * 32 + j + 2];
        sums[0][2] += a[0][0] * b;
        sums[1][2] += a[1][0] * b;
        sums[2][2] += a[2][0] * b;
        sums[3][2] += a[3][0] * b;
        b = B[k * 32 + j + 3];
        sums[0][3] += a[0][0] * b;
        sums[1][3] += a[1][0] * b;
        sums[2][3] += a[2][0] * b;
        sums[3][3] += a[3][0] * b;
        b = B[(k + 1) * 32 + j];
        sums[0][0] += a[0][1] * b;
        sums[1][0] += a[1][1] * b;
        sums[2][0] += a[2][1] * b;
        sums[3][0] += a[3][1] * b;
        b = B[(k + 1) * 32 + j + 1];
        sums[0][1] += a[0][1] * b;
        sums[1][1] += a[1][1] * b;
        sums[2][1] += a[2][1] * b;
        sums[3][1] += a[3][1] * b;
        b = B[(k + 1) * 32 + j + 2];
        sums[0][2] += a[0][1] * b;
        sums[1][2] += a[1][1] * b;
        sums[2][2] += a[2][1] * b;
        sums[3][2] += a[3][1] * b;
        b = B[(k + 1) * 32 + j + 3];
        sums[0][3] += a[0][1] * b;
        sums[1][3] += a[1][1] * b;
        sums[2][3] += a[2][1] * b;
        sums[3][3] += a[3][1] * b;
      }
      // The reduction inputs and k have left scope before the store-loop indices exist.
      for (reg row = 0; row < 4 && i + row < 32; ++row)
        for (reg col = 0; col < 4 && j + col < 32; ++col)
          C[(i + row) * 32 + j + col] = sums[row][col];
    }
  }
}

void gemm_case3(ptr_reg A, ptr_reg B, ptr_reg C, ptr_reg buffer)
{
  // Keep a 4 x 6 output tile in registers for the entire reduction.
  // Peak: 4 pointers + 3 indices + 24 sums + 4 inputs + 1 scalar
  // = 36 registers. Arithmetic temporaries follow the supplied reg API.
  for (reg i = 0; i < 27; i += 4)
  {
    for (reg j = 0; j < 27; j += 6)
    {
      reg sums[4][6]; // reg default construction initializes each sum to zero.
      for (reg k = 0; k < 41; ++k)
      {
        reg a[4];
        a[0] = A[i * 41 + k];
        a[1] = A[(i + 1) * 41 + k];
        a[2] = A[(i + 2) * 41 + k];
        if (i + 3 < 27)
          a[3] = A[(i + 3) * 41 + k];
        reg b;
        b = B[k * 27 + j];
        sums[0][0] += a[0] * b;
        sums[1][0] += a[1] * b;
        sums[2][0] += a[2] * b;
        sums[3][0] += a[3] * b;
        b = B[k * 27 + j + 1];
        sums[0][1] += a[0] * b;
        sums[1][1] += a[1] * b;
        sums[2][1] += a[2] * b;
        sums[3][1] += a[3] * b;
        b = B[k * 27 + j + 2];
        sums[0][2] += a[0] * b;
        sums[1][2] += a[1] * b;
        sums[2][2] += a[2] * b;
        sums[3][2] += a[3] * b;
        if (j + 3 < 27)
        {
          b = B[k * 27 + j + 3];
          sums[0][3] += a[0] * b;
          sums[1][3] += a[1] * b;
          sums[2][3] += a[2] * b;
          sums[3][3] += a[3] * b;
        }
        if (j + 4 < 27)
        {
          b = B[k * 27 + j + 4];
          sums[0][4] += a[0] * b;
          sums[1][4] += a[1] * b;
          sums[2][4] += a[2] * b;
          sums[3][4] += a[3] * b;
        }
        if (j + 5 < 27)
        {
          b = B[k * 27 + j + 5];
          sums[0][5] += a[0] * b;
          sums[1][5] += a[1] * b;
          sums[2][5] += a[2] * b;
          sums[3][5] += a[3] * b;
        }
      }
      // The reduction inputs and k have left scope before the store-loop indices exist.
      for (reg row = 0; row < 4 && i + row < 27; ++row)
        for (reg col = 0; col < 6 && j + col < 27; ++col)
          C[(i + row) * 27 + j + col] = sums[row][col];
    }
  }
}
