
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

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

    #pragma omp parallel for reduction(+:M)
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

    #pragma omp parallel for reduction(+:E)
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


//  Función de medición con muestra representativa del sistema a temp T
void medir(int S[L][L],
           double beta,
           double J,
           int sweeps,
           double *Eprom,
           double *Mprom,
           double *E2prom,
           double *M2prom){

    double sumaE = 0.0;
    double sumaM = 0.0;
    double sumaE2 = 0.0;
    double sumaM2 = 0.0;

    for(int step=0; step<sweeps; step++){

        // un sweep
        for(int n=0; n<L*L; n++){

            metropolis(S,beta,J);
        }

        double E = energia(S,J)/(double)(L*L);

        double M = fabs(magnetizacion(S))/(double)(L*L);

        sumaE += E;
        sumaM += M;

        sumaE2 += E*E;
        sumaM2 += M*M;
    }

    *Eprom  = sumaE/sweeps;
    *Mprom  = sumaM/sweeps;

    *E2prom = sumaE2/sweeps;
    *M2prom = sumaM2/sweeps;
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
    double Tmin = 1.8;
    double Tmax = 2.8;
    double dT   = 0.025;

    int NT = (Tmax - Tmin)/dT + 1;

    // sweeps
    int thermal_sweeps = 10000;
    int measure_sweeps = 10000;

    FILE *file = fopen("datos_temp.txt","w");

    if(file == NULL){

        printf("Error al abrir archivo\n");
        return 1;
    }

    double data[NT][5];

    // loop en temperatura
    #pragma omp parallel for
    for(int t = 0; t < NT; t++){

        double T = Tmin + t*dT;

        double beta = 1.0/T;

        // red privada para cada thread
        int S[L][L];

        // nueva configuración inicial
        inicializar_red(S);

        // thermalización
        thermalizar(S,beta,J,thermal_sweeps);

        // mediciones
        double Eprom, Mprom, E2prom, M2prom;

        medir(S,
              beta,
              J,
              measure_sweeps,
              &Eprom,
              &Mprom,
              &E2prom,
              &M2prom);

        // fluctuaciones
        double sigma_E =
        (E2prom - Eprom*Eprom);

        double sigma_M =
        (M2prom - Mprom*Mprom);
        

        data[t][0] = T;
        data[t][1] = Eprom;
        data[t][2] = Mprom;
        data[t][3] = sigma_E;
        data[t][4] = sigma_M;


        printf("T = %f terminado\n",T);
    }

    for(int t = 0; t < NT; t++){
        for (int j = 0; j < 5; j++)
            fprintf(file,"%f ", data[t][j]);
        

        fprintf(file,"\n");
    }
    

    fclose(file);

    printf("\nSimulación terminada.\n");

    return 0;
}