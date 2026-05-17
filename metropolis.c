#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define L 32                  // tamaño de la red
#define MC_STEPS 10000      // pasos Monte Carlo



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


// Imprimir red (opcional)


void imprimir_red(int S[L][L]){

    for(int i=0;i<L;i++){

        for(int j=0;j<L;j++){

            if(S[i][j] == 1)
                printf("+ ");
            else
                printf("- ");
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

    srand(time(NULL));          // semilla aleatoria

    int S[L][L];

    double J = 1.0;
    double T = 2.0;
    double beta = 1.0/T;

    inicializar_red(S);

    FILE *file = fopen("datos.txt","w");

    if(file == NULL){

        printf("Error al abrir archivo\n");
        return 1;
    }

    // energía y magnetización iniciales
    double E = energia(S,J);
    double m = magnetizacion(S)/(double)(L*L); // magnetización por sitio

    printf("Estado inicial:\n");
    imprimir_red(S);

    

    // Simulación Monte Carlo

    for(int step=0; step<MC_STEPS; step++){

        // un Monte Carlo step = L*L intentos (simula un cambio completo en la grilla)
        for(int n=0; n<L*L; n++){

            metropolis(S,beta,J);
        }

        E = energia(S,J);
        m = magnetizacion(S)/(double)(L*L);

        // guardar datos
        fprintf(file,"%d %f %f\n",step,E,m);

        // imprimir cada cierto tiempo
        //if(step % 1000 == 0){

        //    printf("step = %d   E = %f   M = %f\n",step,E,M);
        //}
    }
        
    printf("Estado final:\n");
    imprimir_red(S);
    fclose(file);

    printf("\nSimulación terminada.\n");
    printf("Datos guardados en datos.txt\n");

    return 0;
}