
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define L 32                 // tamaño de la red
#define MC_STEPS 100000      // pasos Monte Carlo

// Inicializar red de spin aleatoria


void inicializar_red(int S[L][L]){

    for(int i=0;i<L;i++){
        for(int j=0;j<L;j++){

            if(rand()%2==0)         //genera un número random, si es par llenamos con 1
                S[i][j] = 1;       //sino, con -1. >>> 50% y 50%
            else
                S[i][j] = -1;
        }
    }
}

// Magnetización total


double magnetizacion(int S[L][L]){

    double M = 0.0;

    for(int i=0;i<L;i++){
        for(int j=0;j<L;j++){

            M += S[i][j];       // sumamos todos los spin
        }
    }

    return M;
}


// Energía total


double energia(int S[L][L], double J){

    double E = 0.0;

    for(int i=0;i<L;i++){
        for(int j=0;j<L;j++){

            int derecha = S[i][(j+1)%L];
            int abajo   = S[(i+1)%L][j];

            E += -J * S[i][j] * (derecha + abajo);  // solo derecha y abajo para no
        }                                          // contar dos veces
    }

    return E;
}



// Un paso de Metropolis


void metropolis(int S[L][L], double beta, double J){

    // elegir spin aleatorio
    int i = rand()%L;      // tomamos el resto de dividir por L,
    int j = rand()%L;     // un número de 0 hasta L-1

    // vecinos periódicos
    int up    = S[(i-1+L)%L][j];
    int down  = S[(i+1)%L][j];     //de esta forma simulamos mejor una grilla
    int left  = S[i][(j-1+L)%L];  //infinita
    int right = S[i][(j+1)%L];

    int s = S[i][j];

    // deltaE
    double dE = 2.0 * J * s * (up + down + left + right);

    // criterio de Metropolis
    if(dE <= 0){

        S[i][j] *= -1;        // cambiamos automáticamente
    }
    else{

        double r = (double)rand()/RAND_MAX;     // cambiamos con promabilidad p = exp(-beta*dE),
                                               // r va de 0 a 1 aleatoriamente, por lo que 
        if(r < exp(-beta*dE)){                // será menor a p con la misma probabilidad p.

            S[i][j] *= -1;
        }
    }
}


// Función de termalización === con esto alcanzamos el equilibrio
void thermalizar(int S[L][L], double beta, double J, int sweeps){

    for(int step=0; step<sweeps; step++){

        for(int n=0; n<L*L; n++){

            metropolis(S,beta,J);
        }
    }
}




// Correlación instantánea
// Calcula Cinst(R) para UNA configuración


void correlacion_instantanea(int S[L][L], double Cinst[]) {


    // 1. Magnetización instantánea

    double m = magnetizacion(S) / (double)(L*L);
    double m2 = m*m;    // este reemplazará a <Si><Sj>, ya que como
                       // todos los spin son indistinguibles, el valor esperado
                      // de uno es descrito por la magnetización por sitio
 


    // 2. Calcular correlación para cada distancia R
  

    for(int R = 0; R < L/2; R++) {

        double suma = 0.0;

        // recorrer todos los spins referencia
        for(int i = 0; i < L; i++) {
            for(int j = 0; j < L; j++) {            // bexito para la coni <3

                // horizontal
                suma += S[i][j] * S[i][(j + R)%L];

                // vertical
                suma += S[i][j] * S[(i + R)%L][j];
            }
        }

        // promedio espacial
        double promedio = suma / (2.0 * L * L);

        // correlación conectada
        Cinst[R] = promedio - m2;
    }

    // En R=0:
    // C(0)=1-m² exactamente
    Cinst[0] = 1.0 - m2;
}

// Esto nos entrega un arreglo con un valor de correlacion para cada R



// Medir correlación promedio Monte Carlo
// Ahora promediamos sobre configuraciones

void medir_correlacion(int S[L][L],
                       double beta,
                       double J,
                       int N_meas,
                       int skip,
                       double C[]) {


    // correlación instantánea
    double Cinst[L/2];

    // inicializar acumulador
    for(int R = 0; R < L/2; R++) {
        C[R] = 0.0;
    }


    // Loop Monte Carlo


   
    for(int meas = 0; meas < N_meas; meas++) {

        // evolucionar sistema para reducier correlacion entre configuraciones
        for(int k = 0; k < skip; k++) {

            // un sweep
            for(int n = 0; n < L*L; n++) {

                metropolis(S, beta, J);
            }
        }

        // calcular correlación instantánea
        correlacion_instantanea(S, Cinst);

        // acumular
        for(int R = 0; R < L/2; R++) {

            C[R] += Cinst[R];
        }
    }

    // ---------------------------------
    // promedio final
    // ---------------------------------

    for(int R = 0; R < L/2; R++) {

        C[R] /= N_meas;
    }
}

// Esto tambien nos entrega un arreglo de correlacion para cada R, 
// pero esta vez representativo para cada temperatura


// Estimar longitud de correlación xi, ocupando 
// algebra de exponenciales para despejar xi


double estimar_xi(double C[]) {

    double suma = 0.0;
    int contador = 0;

    // usar varios R
    for(int R = 1; R < L/2 - 1; R++) {

        // evitar problemas numéricos
        if(C[R] > 0.0 && C[R+1] > 0.0) {

            double razon = C[R+1] / C[R]; // coef. sucesivos

            // evitar log(1) o log negativos
            if(razon > 0.0 && razon < 0.9) {

                double xi_local = -1.0 / log(razon);

                suma += xi_local;
                contador++;
            }
        }
    }

    // evitar división por cero
    if(contador == 0) {
        return 0.0;
    }

    return suma / contador;
}


// Imprimir red (opcional)

void imprimir_red(int S[L][L]){

    for(int i=0;i<L;i++){

        for(int j=0;j<L;j++){

            if(S[i][j] == 1)
                printf("↑ ");
            else
                printf("↓ ");
        }

        printf("\n");
    }

    printf("\n");
}



// ============================ //
// %%%%%%%%%%%%%%%%%%%%%%%%%%%% //
// ============================ //

// MAIN


int main(){

    srand(time(NULL));

    double J = 1.0;

    // temperaturas
    double Tmin = 1.5;
    double Tmax = 3.0;
    double dT   = 0.025;

    int NT = (Tmax - Tmin)/dT + 1;

    // sweeps
    int thermal_sweeps = 10000;
    int measure_sweeps = 1000;
    int skips = 50;


    // arreglos para guardar resultados
  

    double xi_all[NT];

    double C_all[NT][L/2];


    // LOOP PARALELO


    #pragma omp parallel for
    for(int t = 0; t < NT; t++){

        double T = Tmin + t*dT;

        double beta = 1.0/T;

        // red privada para cada thread
        int S[L][L];

        // inicializar
        inicializar_red(S);

        // thermalizar
        thermalizar(S,
                    beta,
                    J,
                    thermal_sweeps);

        // correlación promedio
        double C[L/2];

        medir_correlacion(S,
                          beta,
                          J,
                          measure_sweeps,
                          skips,
                          C);

        // estimar longitud de correlación
        double xi = estimar_xi(C);

        // guardar resultados
        xi_all[t] = xi;

        for(int R = 0; R < L/2; R++){

            C_all[t][R] = C[R];
        }

        printf("Thread %d -> T = %f terminado\n",
               omp_get_thread_num(),
               T);
    }


    // GUARDAR ARCHIVO ORDENADO

    FILE *file = fopen("datos_corr.txt","w");

    if(file == NULL){

        printf("Error al abrir archivo\n");
        return 1;
    }

    for(int t = 0; t < NT; t++){

        double T = Tmin + t*dT;

        fprintf(file,"%f %f ", T, xi_all[t]);

        for(int R = 0; R < L/2; R++){

            fprintf(file,"%f ", C_all[t][R]);
        }

        fprintf(file,"\n");
    }

    fclose(file);

    printf("\nSimulación terminada.\n");

    return 0;
}