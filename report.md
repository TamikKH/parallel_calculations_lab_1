# Отчет по лабораторной работе №1
# Параллельное умножение матрицы на вектор с использованием MPI в Python

## Сведения о студенте
**Семестр:** 
**Группа:** ПИН-м-о-26-1
**Дисциплина:** Параллельные вычисления
**Студент:** Хетагуров Тамерлан Аланович

## Цель работы
Освоить базовые принципы программирования в модели передачи сообщений (Message Passing) с использованием библиотеки mpi4py для Python.
Получить практические навыки распараллеливания вычислительной задачи (умножение матрицы на вектор) на системы с распределенной памятью.

## Теоретическая часть
### Изученные концепции
- **MPI (Message Passing Interface):** стандарт для организации параллельных вычислений в системах с распределенной памятью. В таких системах каждый процессор имеет свою локальную память, и для обмена данными между процессами используется передача сообщений.

### Ключевые термины
- **Ранг:** уникальный номер процесса в коммуникаторе
- **Коммуникатор:** группа процессов, участвующих в вычислениях
- **Операции точка-точка (Send и Recv):** передача данных между двумя процессами
- **Коллективные операции (Bcast, Scatterv, Gatherv):** — взаимодействие всех процессов

## Практическая часть

### Модуль 1: Умножение матрицы на вектор

#### Задача 1: Последовательная версия
**Цель:** Реализовать последовательную версию умножения матрицы на вектор в файле src/sequential.py.

**Код:**
```python
#!/usr/bin/env python3
import numpy as np


def read_params(filepath="data/in.dat"):
    """Чтение N и M из файла."""
    with open(filepath, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    N = int(lines[0])
    M = int(lines[1])
    return M, N


def read_matrix(filepath="data/AData.dat", M=None, N=None):
    """Чтение матрицы A размерности M x N."""
    with open(filepath, "r") as f:
        values = [float(line.strip()) for line in f if line.strip()]
    A = np.array(values, dtype=np.float64).reshape(M, N)
    return A


def read_vector(filepath="data/xData.dat", N=None):
    """Чтение вектора x длины N."""
    with open(filepath, "r") as f:
        values = [float(line.strip()) for line in f if line.strip()]
    x = np.array(values, dtype=np.float64)
    return x


def write_result(b, filepath="Results_sequential.dat"):
    """Запись результата умножения."""
    with open(filepath, "w") as f:
        for v in b:
            f.write(f"{v}\n")


def sequential_mat_vec_mult(A, x):
    """Последовательное умножение матрицы на вектор."""
    M, N = A.shape
    b = np.zeros(M, dtype=np.float64)
    for j in range(M):
        s = 0.0
        for i in range(N):
            s += A[j, i] * x[i]
        b[j] = s
    return b


def main():
    M, N = read_params("data/in.dat")
    A = read_matrix("data/AData.dat", M, N)
    x = read_vector("data/xData.dat", N)

    b = sequential_mat_vec_mult(A, x)
    write_result(b, "Results_sequential.dat")

    print("Последовательная версия: результат сохранен в Results_sequential.dat")
    print(f"Размер матрицы: {M}x{N}")


if __name__ == "__main__":
    main()
```

**Проверка:**
```bash
python src/sequential.py
```

**Результаты:**
```bash
Последовательная версия: результат сохранен в Results_sequential.dat
Размер матрицы: 7x5
```

|Results_sequential.dat|
|------------------------|
|75.0|
|72.0|
|96.0|
|79.0|
|101.0|
|82.0|
|88.0|


#### Задача 2: Параллельная версия с Send/Recv
**Цель:** Реализовать параллельную версию с использованием операций точка-точка Send и Recv.

**Код:**
```python
#!/usr/bin/env python3
import numpy as np
from mpi4py import MPI


def read_params(filepath="data/in.dat"):
    with open(filepath, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    return int(lines[1]), int(lines[0])  # Возвращаем M, N


def read_matrix(filepath="data/AData.dat", M=None, N=None):
    with open(filepath, "r") as f:
        values = [float(line.strip()) for line in f if line.strip()]
    return np.array(values, dtype=np.float64).reshape(M, N)


def read_vector(filepath="data/xData.dat", N=None):
    with open(filepath, "r") as f:
        values = [float(line.strip()) for line in f if line.strip()]
    return np.array(values, dtype=np.float64)


def write_result(b, filepath="Results_parallel_send_recv.dat"):
    with open(filepath, "w") as f:
        for v in b:
            f.write(f"{v}\n")


def auxiliary_arrays_determination(M, numprocs):
    ave, res = divmod(M, numprocs)
    rcounts = np.empty(numprocs, dtype=np.int32)
    displs = np.empty(numprocs, dtype=np.int32)
    displs[0] = 0
    for k in range(numprocs):
        rcounts[k] = ave + 1 if k < res else ave
        if k > 0:
            displs[k] = displs[k - 1] + rcounts[k - 1]
    return rcounts, displs


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    numprocs = comm.Get_size()

    if rank == 0:
        M, N = read_params("data/in.dat")
    else:
        M = N = None

    M = comm.bcast(M, root=0)
    N = comm.bcast(N, root=0)

    rcounts, displs = auxiliary_arrays_determination(M, numprocs)
    local_M = int(rcounts[rank])

    if rank == 0:
        A = read_matrix("data/AData.dat", M=M, N=N)
        x = read_vector("data/xData.dat", N=N)
    else:
        A = None
        x = None

    x = comm.bcast(x, root=0)

    A_part = np.empty((local_M, N), dtype=np.float64)

    if rank == 0:
        A_part[:, :] = A[0:rcounts[0], :]
        reqs = []
        for dest in range(1, numprocs):
            row_start = int(displs[dest])
            row_count = int(rcounts[dest])
            if row_count > 0:
                reqs.append(comm.Isend(A[row_start:row_start + row_count, :].copy(), dest=dest, tag=100))
        MPI.Request.Waitall(reqs)
    else:
        if local_M > 0:
            comm.Recv(A_part, source=0, tag=100)

    b_part = np.zeros(local_M, dtype=np.float64)
    for j in range(local_M):
        s = 0.0
        for i in range(N):
            s += A_part[j, i] * x[i]
        b_part[j] = s

    if rank == 0:
        b = np.zeros(M, dtype=np.float64)
        b[0:rcounts[0]] = b_part
        for src in range(1, numprocs):
            row_start = int(displs[src])
            row_count = int(rcounts[src])
            if row_count > 0:
                buf = np.empty(row_count, dtype=np.float64)
                comm.Recv(buf, source=src, tag=200)
                b[row_start:row_start + row_count] = buf

        write_result(b, "Results_parallel_send_recv.dat")
        print("Параллельная версия (Send/Recv): результат сохранен в Results_parallel_send_recv.dat")
    else:
        if local_M > 0:
            comm.Send(b_part.copy(), dest=0, tag=200)


if __name__ == "__main__":
    main()
```

**Проверка:**
```bash
python src/parallel_send_recv.py
```

**Результаты:**
```bash
Параллельная версия (Send/Recv): результат сохранен в Results_parallel_send_recv.dat
```

|Results_parallel_send_recv.dat|
|------------------------|
|75.0|
|72.0|
|96.0|
|79.0|
|101.0|
|82.0|
|88.0|


#### Задача 3: Параллельная версия с Scatterv/Gatherv
**Цель:** Реализовать параллельную версию с использованием коллективных операций Scatterv и Gatherv.

**Код:**
```python
#!/usr/bin/env python3
import numpy as np
from mpi4py import MPI

def read_params(filepath="data/in.dat"):
    with open(filepath, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    return int(lines[1]), int(lines[0]) # M, N

def read_matrix(filepath="data/AData.dat", M=None, N=None):
    with open(filepath, "r") as f:
        values = [float(line.strip()) for line in f if line.strip()]
    return np.array(values, dtype=np.float64).reshape(M, N)

def read_vector(filepath="data/xData.dat", N=None):
    with open(filepath, "r") as f:
        values = [float(line.strip()) for line in f if line.strip()]
    return np.array(values, dtype=np.float64)

def write_result(b, filepath="Results_parallel_scatterv.dat"):
    with open(filepath, "w") as f:
        for v in b:
            f.write(f"{v}\n")

def auxiliary_arrays_determination(M, numprocs):
    ave, res = divmod(M, numprocs)
    rcounts = np.empty(numprocs, dtype=np.int32)
    displs = np.empty(numprocs, dtype=np.int32)
    displs[0] = 0
    for k in range(numprocs):
        rcounts[k] = ave + 1 if k < res else ave
        if k > 0:
            displs[k] = displs[k - 1] + rcounts[k - 1]
    return rcounts, displs

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    numprocs = comm.Get_size()

    if rank == 0:
        M, N = read_params("data/in.dat")
    else:
        M = N = None

    M = comm.bcast(M, root=0)
    N = comm.bcast(N, root=0)

    rcounts_rows, displs_rows = auxiliary_arrays_determination(M, numprocs)
    local_M = int(rcounts_rows[rank])

    sendcounts_A = (rcounts_rows * N).astype(np.int32)
    displs_A = (displs_rows * N).astype(np.int32)

    if rank == 0:
        A = read_matrix("data/AData.dat", M=M, N=N)
        x = read_vector("data/xData.dat", N=N)
    else:
        A = None
        x = None

    x = comm.bcast(x, root=0)

    A_part = np.empty((local_M, N), dtype=np.float64)
    comm.Scatterv([A, sendcounts_A, displs_A, MPI.DOUBLE],
                  [A_part, local_M * N, MPI.DOUBLE],
                  root=0)

    b_part = np.zeros(local_M, dtype=np.float64)
    for j in range(local_M):
        s = 0.0
        for i in range(N):
            s += A_part[j, i] * x[i]
        b_part[j] = s

    if rank == 0:
        b = np.empty(M, dtype=np.float64)
    else:
        b = None

    comm.Gatherv([b_part, local_M, MPI.DOUBLE],
                 [b, rcounts_rows, displs_rows, MPI.DOUBLE],
                 root=0)

    if rank == 0:
        write_result(b, "Results_parallel_scatterv.dat")
        print("Параллельная версия (Scatterv/Gatherv): результат сохранен в Results_parallel_scatterv.dat")

if __name__ == "__main__":
    main()
```

**Проверка:**
```bash
python src/parallel_scatterv.py
```

**Результаты:**
```bash
Execution time: 0.0010 seconds
14.0
32.0
50.0
68.0
86.0
```

|Results_parallel_scatterv.dat|
|------------------------|
|75.0|
|72.0|
|96.0|
|79.0|
|101.0|
|82.0|
|88.0|

#### Задача 4: Обработка произвольного размера
**Цель:** Убедиться, что ваша программа корректно работает, когда M не делится без остатка на число процессов.

**Выполненные действия:**
1. Запускаем скрипт parallel_send_recv.py с 1, 2, 3 и 4 процессами

**Проверка:**
```bash
mpiexec -n 1 python src/parallel_send_recv.py
mpiexec -n 2 python src/parallel_send_recv.py
mpiexec -n 3 python src/parallel_send_recv.py
mpiexec -n 4 python src/parallel_send_recv.py
```

**Результаты:**
|Results_parallel_send_recv.dat|
|------------------------|
|75.0|
|72.0|
|96.0|
|79.0|
|101.0|
|82.0|
|88.0|

**Выводы и объяснения:**
Скорость работы программы на последовательной версии примерно идентично скорости работы программы на параллельных версиях.


## Результаты выполнения

### Сводная таблица результатов
| Модуль | Задача | Статус | Ключевые наблюдения |
|--------|--------|--------|---------------------|
| 1 | 1 | ✅ Выполнено | Корректное чтение данных, вычисление, запись результата |
| 1 | 2 | ✅ Выполнено | Корректная реализация с обработкой произвольного размера |
| 1 | 3 | ✅ Выполнено | Корректная реализация с обработкой произвольного размера |
| 1 | 4 | ✅ Выполнено | Корректная работа при M % numprocs != 0 |

