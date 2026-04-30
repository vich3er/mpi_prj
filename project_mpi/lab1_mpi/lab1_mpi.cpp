#define _CRT_SECURE_NO_WARNINGS

/* підключення заголовкових файлів:
   mpi.h     - бібліотека для паралельних обчислень через mpi (message passing interface)
   stdio.h   - стандартний ввід/вивід (printf, fprintf, fgets, fopen тощо)
   stdlib.h  - загальні функції (malloc, free, atoi, rand, srand тощо)
   string.h  - операції над рядками (не використовується напряму, але може знадобитись)
   math.h    - математичні функції (sin, cos, fabs)
   time.h    - функція time() для отримання поточного часу (використовується як зерно генератора)
   float.h   - константи для типу double (dbl_max, dbl_min)
   direct.h  - функція _getcwd() для отримання поточної робочої директорії (windows-специфічно) */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <float.h>
#include <direct.h>

   /* максимально допустимий розмір масиву, щоб уникнути надмірного виділення пам'яті */
#define MAX_ARRAY_SIZE  10000000

/* розмір масиву за замовчуванням, якщо користувач не вказав інший */
#define DEFAULT_SIZE    1000000

/* назва файлу, в який записуються підсумкові результати роботи програми */
#define OUTPUT_FILE     "results.txt"

/* назва файлу, з якого зчитується масив у ручному режимі введення */
#define INPUT_FILE      "input.txt"

/* константи, що позначають режими введення даних:
   mode_manual   - зчитування з файлу input.txt
   mode_random   - генерація випадкових чисел
   mode_function - заповнення масиву за математичною функцією */
#define MODE_MANUAL     0
#define MODE_RANDOM     1
#define MODE_FUNCTION   2

   /* тег повідомлення mpi, що використовується при пересиланні локальних результатів від робочих процесів до кореневого */
#define TAG_REPORT      20

/* оголошення прототипів допоміжних функцій */
void sequential_search(const double* arr, int n,
    double* max_val, int* max_idx,
    double* min_val, int* min_idx);
void generate_random_array(double* arr, int n, unsigned int seed);
void generate_function_array(double* arr, int n);
int  read_manual_array(double** arr);
void print_array_preview(const double* arr, int n, int rank);
void write_results(const char* filename,
    double seq_max, int seq_max_idx,
    double seq_min, int seq_min_idx,
    double par_max, int par_max_idx,
    double par_min, int par_min_idx,
    double seq_time, double par_time,
    int n, int num_procs,
    const double* all_local_max, const double* all_local_min,
    int num_procs_total);

int main(int argc, char* argv[])
{
    /* rank - номер поточного процесу в комунікаторі mpi_comm_world (від 0 до size-1)
       size - загальна кількість запущених mpi-процесів */
    int rank, size;

    /* ініціалізація mpi-середовища; після цього виклику кожен процес може
       звертатись до функцій бібліотеки mpi */
    MPI_Init(&argc, &argv);

    /* отримуємо порядковий номер поточного процесу */
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    /* отримуємо загальну кількість процесів у групі */
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* початкові значення параметрів: розмір масиву, режим введення та зерно генератора */
    int n = DEFAULT_SIZE;
    int mode = MODE_RANDOM;
    unsigned int seed = (unsigned int)time(NULL);

    /* блок налаштування виконується лише на кореневому процесі (rank == 0),
       оскільки тільки він взаємодіє з користувачем через консоль */
    if (rank == 0) {
        printf("  Parallel Max/Min Search  |  MPI processes: %d\n", size);

        /* якщо аргументи командного рядка передано - зчитуємо їх:
           argv[1] - розмір масиву, argv[2] - режим введення */
        if (argc >= 2) n = atoi(argv[1]);
        if (argc >= 3) mode = atoi(argv[2]);

        /* якщо аргументи не передано - запитуємо у користувача в інтерактивному режимі */
        if (argc < 3) {
            printf("Array size [default %d]: ", DEFAULT_SIZE);
            fflush(stdout);
            char buf[64];

            /* зчитуємо рядок з консолі; якщо він не порожній - перетворюємо на число */
            if (fgets(buf, sizeof(buf), stdin) && buf[0] != '\n')
                n = atoi(buf);

            printf("Input mode:\n");
            printf("  0 - Manual (from file %s)\n", INPUT_FILE);
            printf("  1 - Random generation\n");
            printf("  2 - Function f(i) = sin(i)*cos(i/2)+i*0.001\n");
            printf("Select [0/1/2, default 1]: ");
            fflush(stdout);
            if (fgets(buf, sizeof(buf), stdin) && buf[0] != '\n')
                mode = atoi(buf);
        }

        /* перевірка коректності розміру масиву для не-ручного режиму */
        if (mode != MODE_MANUAL && (n < 1 || n > MAX_ARRAY_SIZE)) {
            fprintf(stderr, "Invalid size %d, using default %d\n", n, DEFAULT_SIZE);
            n = DEFAULT_SIZE;
        }

        /* перевірка коректності режиму; якщо некоректний - встановлюємо random */
        if (mode < 0 || mode > 2) mode = MODE_RANDOM;

        printf("Input mode : %s\n",
            mode == MODE_MANUAL ? "manual (file)" :
            mode == MODE_RANDOM ? "random" : "function");
    }

    /* розсилаємо параметри від кореневого процесу до всіх інших,
       щоб кожен процес знав розмір масиву, режим і зерно генератора */
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&mode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&seed, 1, MPI_UNSIGNED, 0, MPI_COMM_WORLD);

    /* вказівник на масив даних; виділяється лише на кореневому процесі */
    double* array = NULL;

    if (rank == 0) {
        if (mode == MODE_MANUAL) {
            /* зчитуємо масив з файлу; функція сама виділяє пам'ять і повертає реальний розмір */
            n = read_manual_array(&array);
            if (n == 0) {
                /* якщо файл не вдалося прочитати - аварійно завершуємо всі процеси */
                fprintf(stderr, "Failed to read input file\n");
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }
        else {
            /* виділяємо пам'ять для масиву і заповнюємо його відповідно до обраного режиму */
            array = (double*)malloc((size_t)n * sizeof(double));
            if (!array) { fprintf(stderr, "Allocation failed\n"); MPI_Abort(MPI_COMM_WORLD, 1); }

            if (mode == MODE_FUNCTION) generate_function_array(array, n);
            else                       generate_random_array(array, n, seed);
        }
        printf("Array size : %d\n", n);
        printf("\n");

        /* виводимо перші кілька елементів масиву для попереднього огляду */
        print_array_preview(array, n, rank);
    }

    /* повторна розсилка n потрібна на випадок ручного режиму,
       коли реальний розмір масиву стає відомий лише після зчитування файлу */
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    /* змінні для зберігання результатів послідовного пошуку */
    double seq_max = -DBL_MAX, seq_min = DBL_MAX;
    int    seq_max_idx = 0, seq_min_idx = 0;
    double seq_time = 0.0;

    /* послідовний пошук виконується лише на кореневому процесі для порівняння з паралельним */
    if (rank == 0) {
        double t0 = MPI_Wtime();
        sequential_search(array, n, &seq_max, &seq_max_idx, &seq_min, &seq_min_idx);
        seq_time = MPI_Wtime() - t0;

        printf("[Sequential]  max = %.6f (idx %d), min = %.6f (idx %d), time = %.6f s\n",
            seq_max, seq_max_idx, seq_min, seq_min_idx, seq_time);
    }

    /* обчислюємо базовий розмір частини масиву для кожного процесу та залишок */
    int base_chunk = n / size;
    int remainder = n % size;

    /* масиви кількостей елементів і зміщень для mpi_scatterv; виділяються тільки на root */
    int* sendcounts = NULL, * displs = NULL;

    if (rank == 0) {
        sendcounts = (int*)malloc(size * sizeof(int));
        displs = (int*)malloc(size * sizeof(int));
        int off = 0;

        /* перші 'remainder' процесів отримують на один елемент більше,
           щоб рівномірно розподілити залишок */
        for (int i = 0; i < size; i++) {
            sendcounts[i] = base_chunk + (i < remainder ? 1 : 0);
            displs[i] = off;
            off += sendcounts[i];
        }
    }

    /* кожен процес отримує свій індивідуальний розмір частини масиву */
    int my_count;
    MPI_Scatter(rank == 0 ? sendcounts : NULL, 1, MPI_INT,
        &my_count, 1, MPI_INT, 0, MPI_COMM_WORLD);

    /* виділяємо пам'ять під локальну частину масиву поточного процесу */
    double* local = (double*)malloc((size_t)my_count * sizeof(double));

    /* розсилаємо частини масиву кожному процесу; процес i отримує sendcounts[i] елементів
       починаючи з позиції displs[i] у глобальному масиві */
    MPI_Scatterv(array, sendcounts, displs, MPI_DOUBLE,
        local, my_count, MPI_DOUBLE,
        0, MPI_COMM_WORLD);

    /* розбиваємо всі процеси на дві підгрупи за парністю рангу:
       color=0 - парні ранги (0, 2, 4, ...), color=1 - непарні (1, 3, 5, ...) */
    int color = rank % 2;
    MPI_Comm group_comm;
    MPI_Comm_split(MPI_COMM_WORLD, color, rank, &group_comm);

    /* отримуємо ранг і розмір у межах нової підгрупи */
    int group_rank, group_size;
    MPI_Comm_rank(group_comm, &group_rank);
    MPI_Comm_size(group_comm, &group_size);

    /* формуємо групу лише з парних рангів (rank 0, 2, 4, ...) за допомогою mpi_group */
    MPI_Group world_group, sub_group;
    MPI_Comm_group(MPI_COMM_WORLD, &world_group);

    int n_even = (size + 1) / 2;
    int* even_ranks = (int*)malloc(n_even * sizeof(int));
    for (int i = 0; i < n_even; i++) even_ranks[i] = 2 * i;

    /* створюємо підгрупу, що включає лише парні ранги */
    MPI_Group_incl(world_group, n_even, even_ranks, &sub_group);
    free(even_ranks);

    /* синхронізуємо всі процеси перед початком вимірювання часу паралельного алгоритму */
    MPI_Barrier(MPI_COMM_WORLD);
    double par_start = MPI_Wtime();

    /* ініціалізуємо локальні максимум і мінімум граничними значеннями */
    double local_max = -DBL_MAX, local_min = DBL_MAX;
    int    local_max_idx = 0, local_min_idx = 0;

    /* збираємо кількості елементів у кожному процесі, щоб обчислити глобальне зміщення.
       це потрібно для визначення реального індексу елемента у вихідному масиві */
    int* all_counts = (int*)malloc(size * sizeof(int));
    MPI_Allgather(&my_count, 1, MPI_INT, all_counts, 1, MPI_INT, MPI_COMM_WORLD);

    /* обчислюємо глобальний індекс першого елемента в локальному масиві поточного процесу */
    int offset = 0;
    for (int i = 0; i < rank; i++) offset += all_counts[i];
    free(all_counts);

    /* перебираємо локальну частину масиву і знаходимо локальні максимум та мінімум
       з урахуванням глобального індексу елемента */
    for (int i = 0; i < my_count; i++) {
        if (local[i] > local_max) { local_max = local[i]; local_max_idx = offset + i; }
        if (local[i] < local_min) { local_min = local[i]; local_min_idx = offset + i; }
    }

    /* буфер для надсилання чотирьох значень: максимум, його індекс, мінімум, його індекс */
    double send_buf[4] = { local_max, (double)local_max_idx,
                           local_min, (double)local_min_idx };
    double recv_buf[4];
    MPI_Request req;

    /* неблокуючий обмін: кожен робочий процес надсилає свої локальні результати кореневому.
       використовуємо mpi_isend/mpi_irecv для демонстрації неблокуючих операцій,
       але одразу чекаємо завершення через mpi_wait (фактично блокуючий режим) */
    if (rank != 0) {
        /* робочий процес надсилає свої результати кореневому (rank 0) */
        MPI_Isend(send_buf, 4, MPI_DOUBLE, 0, TAG_REPORT, MPI_COMM_WORLD, &req);
        MPI_Wait(&req, MPI_STATUS_IGNORE);
    }
    else {
        /* кореневий процес послідовно приймає результати від кожного робочого процесу */
        for (int src = 1; src < size; src++) {
            MPI_Irecv(recv_buf, 4, MPI_DOUBLE, src, TAG_REPORT, MPI_COMM_WORLD, &req);
            MPI_Wait(&req, MPI_STATUS_IGNORE);
        }
    }

    /* структури для редукції: поле val зберігає значення, rank_idx - відповідний індекс у масиві.
       mpi_double_int - вбудований складений тип mpi для операцій maxloc/minloc */
    struct { double val; int rank_idx; } send_max, send_min, glob_max, glob_min;

    send_max.val = local_max; send_max.rank_idx = local_max_idx;
    send_min.val = local_min; send_min.rank_idx = local_min_idx;

    /* глобальна редукція по всіх процесах:
       mpi_maxloc знаходить максимальне val і зберігає відповідний rank_idx,
       mpi_minloc аналогічно для мінімуму; результат потрапляє до процесу 0 */
    MPI_Reduce(&send_max, &glob_max, 1, MPI_DOUBLE_INT, MPI_MAXLOC, 0, MPI_COMM_WORLD);
    MPI_Reduce(&send_min, &glob_min, 1, MPI_DOUBLE_INT, MPI_MINLOC, 0, MPI_COMM_WORLD);

    /* внутрішньогрупова редукція: парні процеси знаходять максимум у своїй підгрупі,
       непарні - мінімум; це демонструє роботу з підкомунікаторами */
    struct { double val; int rank_idx; } grp_result, grp_out;

    if (color == 0) {
        /* парні процеси виконують редукцію на максимум у межах своєї групи */
        grp_result.val = local_max; grp_result.rank_idx = local_max_idx;
        MPI_Reduce(&grp_result, &grp_out, 1, MPI_DOUBLE_INT, MPI_MAXLOC, 0, group_comm);
    }
    else {
        /* непарні процеси виконують редукцію на мінімум у межах своєї групи */
        grp_result.val = local_min; grp_result.rank_idx = local_min_idx;
        MPI_Reduce(&grp_result, &grp_out, 1, MPI_DOUBLE_INT, MPI_MINLOC, 0, group_comm);
    }

    /* синхронізуємо всі процеси і фіксуємо час завершення паралельної частини */
    MPI_Barrier(MPI_COMM_WORLD);
    double par_time = MPI_Wtime() - par_start;

    /* збираємо локальні максимуми і мінімуми з усіх процесів на кореневий для звіту */
    double* all_local_max = NULL, * all_local_min = NULL;
    if (rank == 0) {
        all_local_max = (double*)malloc(size * sizeof(double));
        all_local_min = (double*)malloc(size * sizeof(double));
    }
    MPI_Gather(&local_max, 1, MPI_DOUBLE, all_local_max, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(&local_min, 1, MPI_DOUBLE, all_local_min, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    /* підсумковий вивід і запис у файл виконуються тільки на кореневому процесі */
    if (rank == 0) {
        double par_max = glob_max.val; int par_max_idx = glob_max.rank_idx;
        double par_min = glob_min.val; int par_min_idx = glob_min.rank_idx;

        printf("\n[Parallel]    max = %.6f (idx %d), min = %.6f (idx %d), time = %.6f s\n",
            par_max, par_max_idx, par_min, par_min_idx, par_time);

        /* виводимо локальні максимум і мінімум для кожного процесу окремо */
        printf("\n--- Per-process local results ---\n");
        for (int i = 0; i < size; i++)
            printf("  Process %2d : local_max = %10.4f, local_min = %10.4f\n",
                i, all_local_max[i], all_local_min[i]);

        /* обчислюємо прискорення (speedup) і ефективність паралельного алгоритму */
        double speedup = (par_time > 1e-9) ? seq_time / par_time : 0.0;
        double efficiency = speedup / size * 100.0;

        printf("\n--- Performance ---\n");
        printf("  Sequential time : %.6f s\n", seq_time);
        printf("  Parallel   time : %.6f s\n", par_time);
        printf("  Speedup         : %.2fx\n", speedup);
        printf("  Efficiency      : %.1f%%\n", efficiency);

        /* перевіряємо, чи збігаються результати послідовного та паралельного алгоритмів */
        int match = (fabs(seq_max - par_max) < 1e-9 && seq_max_idx == par_max_idx &&
            fabs(seq_min - par_min) < 1e-9 && seq_min_idx == par_min_idx);
        printf("\n  Result verification: %s\n", match ? "PASSED" : "FAILED");

        /* записуємо всі результати у текстовий файл */
        write_results(OUTPUT_FILE,
            seq_max, seq_max_idx, seq_min, seq_min_idx,
            par_max, par_max_idx, par_min, par_min_idx,
            seq_time, par_time, n, size,
            all_local_max, all_local_min, size);

        printf("\nResults written to %s\n", OUTPUT_FILE);

        /* звільняємо всю пам'ять, виділену на кореневому процесі */
        free(all_local_max);
        free(all_local_min);
        free(sendcounts);
        free(displs);
        free(array);
    }

    /* звільняємо локальний буфер кожного процесу */
    free(local);

    /* звільняємо mpi-групи та підкомунікатор */
    MPI_Group_free(&sub_group);
    MPI_Group_free(&world_group);
    MPI_Comm_free(&group_comm);

    /* завершуємо роботу mpi-середовища */
    MPI_Finalize();
    return 0;
}

/* послідовний пошук максимуму і мінімуму в масиві arr довжиною n.
   результати записуються у вихідні параметри: max_val, max_idx, min_val, min_idx.
   використовується лише на кореневому процесі для порівняння з паралельним алгоритмом */
void sequential_search(const double* arr, int n,
    double* max_val, int* max_idx,
    double* min_val, int* min_idx)
{
    /* ініціалізуємо максимум і мінімум першим елементом масиву */
    *max_val = arr[0]; *max_idx = 0;
    *min_val = arr[0]; *min_idx = 0;

    /* перебираємо решту елементів і оновлюємо максимум/мінімум при знаходженні кращого */
    for (int i = 1; i < n; i++) {
        if (arr[i] > *max_val) { *max_val = arr[i]; *max_idx = i; }
        if (arr[i] < *min_val) { *min_val = arr[i]; *min_idx = i; }
    }
}

/* заповнення масиву arr довжиною n псевдовипадковими числами з діапазону [-1000, 1000].
   seed - зерно генератора для відтворюваності результатів.
   для гарантованого знаходження екстремумів вставляємо фіксовані значення:
   -9999.0 на позиції n/4 та 9999.0 на позиції 3*n/4 */
void generate_random_array(double* arr, int n, unsigned int seed)
{
    srand(seed);
    for (int i = 0; i < n; i++)
        arr[i] = -1000.0 + ((double)rand() / RAND_MAX) * 2000.0;

    /* вставляємо відомі екстремуми для подальшої перевірки коректності алгоритму */
    arr[n / 4] = -9999.0;
    arr[3 * n / 4] = 9999.0;
}

/* заповнення масиву arr довжиною n значеннями математичної функції:
   f(i) = sin(i) * cos(i/2) + i * 0.001
   функція поєднує тригонометричні коливання та лінійне зростання */
void generate_function_array(double* arr, int n)
{
    for (int i = 0; i < n; i++)
        arr[i] = sin((double)i) * cos((double)i / 2.0) + (double)i * 0.001;
}

/* зчитування масиву з текстового файлу input.txt.
   перший рядок файлу містить кількість елементів n,
   далі йдуть самі числа у довільному форматі (пробіли, нові рядки).
   функція виділяє пам'ять під масив і записує адресу у *arr.
   повертає реальну кількість прочитаних елементів або 0 у разі помилки */
int read_manual_array(double** arr)
{
    FILE* fp = fopen(INPUT_FILE, "r");
    if (!fp) {
        /* якщо файл не знайдено - виводимо поточну директорію для діагностики */
        char cwd[512];
        _getcwd(cwd, sizeof(cwd));
        printf("Looking for '%s' in: %s\n", INPUT_FILE, cwd);
        return 0;
    }

    /* перевіряємо наявність bom (byte order mark) utf-8 на початку файлу.
       якщо bom присутній (ef bb bf) - пропускаємо його, інакше - повертаємось на початок */
    unsigned char bom[3] = { 0 };
    if (fread(bom, 1, 3, fp) == 3) {
        if (!(bom[0] == 0xEF && bom[1] == 0xBB && bom[2] == 0xBF))
            fseek(fp, 0, SEEK_SET);
    }
    else {
        fseek(fp, 0, SEEK_SET);
    }

    /* зчитуємо кількість елементів з першого рядка файлу */
    int n;
    if (fscanf(fp, "%d", &n) != 1 || n < 1) {
        printf("Invalid count in '%s'.\n", INPUT_FILE);
        fclose(fp);
        return 0;
    }

    /* виділяємо пам'ять під масив */
    *arr = (double*)malloc((size_t)n * sizeof(double));
    if (!*arr) { fclose(fp); return 0; }

    /* зчитуємо елементи; якщо елемент не вдалося прочитати - підставляємо 0.0 */
    for (int i = 0; i < n; i++)
        if (fscanf(fp, "%lf", &(*arr)[i]) != 1) (*arr)[i] = 0.0;

    fclose(fp);
    return n;
}

/* виводить перші кілька елементів масиву у консоль для попереднього огляду.
   виклик дозволений тільки на кореневому процесі (rank == 0).
   якщо масив менший за 10 елементів - виводяться всі елементи */
void print_array_preview(const double* arr, int n, int rank)
{
    if (rank != 0) return;

    int preview = (n < 10) ? n : 10;
    printf("Array preview (first %d elements): ", preview);
    for (int i = 0; i < preview; i++) printf("%.2f ", arr[i]);
    printf("...\n\n");
}

/* записує підсумкові результати роботи програми у текстовий файл filename.
   включає результати послідовного та паралельного алгоритмів,
   показники продуктивності (прискорення, ефективність)
   та локальні екстремуми кожного процесу */
void write_results(const char* filename,
    double seq_max, int seq_max_idx,
    double seq_min, int seq_min_idx,
    double par_max, int par_max_idx,
    double par_min, int par_min_idx,
    double seq_time, double par_time,
    int n, int num_procs,
    const double* all_local_max, const double* all_local_min,
    int num_procs_total)
{
    FILE* fp = fopen(filename, "w");
    if (!fp) { perror("Cannot open output file"); return; }

    fprintf(fp, "  PARALLEL MAX/MIN SEARCH  -  RESULTS\n");
    fprintf(fp, "Array size   : %d\n", n);
    fprintf(fp, "MPI processes: %d\n\n", num_procs);

    /* виводимо результати послідовного алгоритму */
    fprintf(fp, "Sequential\n");
    fprintf(fp, "  Maximum : %.6f  at index %d\n", seq_max, seq_max_idx);
    fprintf(fp, "  Minimum : %.6f  at index %d\n", seq_min, seq_min_idx);
    fprintf(fp, "  Time    : %.6f s\n\n", seq_time);

    /* виводимо результати паралельного алгоритму */
    fprintf(fp, "  Parallel \n");
    fprintf(fp, "  Maximum : %.6f  at index %d\n", par_max, par_max_idx);
    fprintf(fp, "  Minimum : %.6f  at index %d\n", par_min, par_min_idx);
    fprintf(fp, "  Time    : %.6f s\n\n", par_time);

    /* обчислюємо і виводимо метрики продуктивності */
    double speedup = (par_time > 1e-9) ? seq_time / par_time : 0.0;
    double efficiency = speedup / num_procs * 100.0;
    fprintf(fp, "  Performance \n");
    fprintf(fp, "  Speedup    : %.2fx\n", speedup);
    fprintf(fp, "  Efficiency : %.1f%%\n\n", efficiency);

    /* виводимо локальні екстремуми кожного процесу */
    fprintf(fp, "Per-process local results\n");
    for (int i = 0; i < num_procs_total; i++)
        fprintf(fp, "  Process %2d : max = %12.4f,  min = %12.4f\n",
            i, all_local_max[i], all_local_min[i]);

    fclose(fp);
}
