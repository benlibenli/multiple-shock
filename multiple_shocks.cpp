#include "omp.h"
#include <iostream>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <cmath>
#include <sys/time.h>
using namespace std;

#define pi 3.1415926
#define yr 31536000.0
#define Msun 1.98847e33
#define me 9.1e-28
#define mp 1.673e-24
#define mH 1.674e-24
#define c 3.0e10
#define e 4.8e-10
#define mec2 8.19e-7
#define mpc2 1.5e-3
#define r0 e * e / mec2
#define kB 1.38e-16
#define sigmaT 6.65e-25
#define pc 3.08e18
#define h 6.626e-27
#define hbar h / 2.0 / pi
#define eV 1.6e-12 // erg
#define GeV 1.6e-3
#define TeV 1.6
#define PeV 1.6e3

int main(){

    struct timeval start, end;
    gettimeofday(&start, NULL);
    cout << "wait..." <<endl;

    int i, j, k, l;

    double zs = 15.0*pc;
    double zb = 100.0*pc;
    double zc = 150.0*pc;

    double u1 = 1.6e8;
    double u2 = u1/4.0;
    double u3 = u2/4.0;

    // create meshgrid in momentum space

    int nj = 9001;
    double p[nj];
    for(j=0; j<nj; ++j){
        p[j] = pow(10.0, j*9.0/(nj-1))*GeV/c;
    }

    double D1[nj], D2[nj], D3[nj];
    for(j=0; j<nj; ++j){
        D1[j] = 1.0e26*pow(p[j]*c/GeV, 1.0/3.0);
        D2[j] = 1.0e26*pow(p[j]*c/GeV, 1.0/3.0);
        D3[j] = 1.0e26*pow(p[j]*c/GeV, 1.0/3.0);
    }

    double a1[nj], a2[nj], a3[nj], a4[nj];
    for(j=0; j<nj; ++j){
        a1[j] = 3.0/(u2-u1) * (u2/(exp(u2*(zb-zs)/D2[j])-1.0) + u1);
        a2[j] = -3.0/(u2-u1) * u2/(exp(u2*(zb-zs)/D2[j])-1.0);
        a3[j] = -3.0/(u3-u2) * u2/(1.0-exp(u2*(zs-zb)/D2[j]));
        a4[j] = 3.0/(u3-u2) * (u3/(exp(u3*(zc-zb)/D3[j])-1.0) + u2/(1.0-exp(u2*(zs-zb)/D2[j])));
    }

    // initial fs

    double fs[nj] = {0.0}, fb[nj] = {0.0};
    for(j=0; j<nj; ++j){
        for(l=0; l<j; ++l){
            fs[j] += a1[l]/p[l]*(p[l+1]-p[l]);
        }
        fs[j] = exp(fs[j]);
    }

    ofstream fout;

    fout.open("fs0.csv");
    for(j=0; j<nj; ++j)
        fout << fs[j] << endl;
    fout.close();

    for(i=0; i<10; ++i){

        double Int1, Int2;

        // calculate fb
        #pragma omp parallel for private(Int1, Int2, k, l) shared(p, fs, fb) num_threads(30)
        for(j=0; j<nj; ++j){

            Int1 = 0.0;
            for(k=0; k<j; ++k){
                Int2 = 0.0;
                for(l=k; l<j; ++l){
                    Int2 += a4[l]/p[l]*(p[l+1]-p[l]);
                }
                Int1 += exp(Int2) * fs[k]*a3[k]/p[k]*(p[k+1]-p[k]);
            }


            // 1. injection at Rb
            // Int2 = 0.0;
            // for(l=0; l<j; ++l){
            //     Int2 += a4[l]/p[l]*(p[l+1]-p[l]);
            // }
            // Int2 = exp(Int2);

            // fb[j] = Int1 + Int2;

            // 2. no injection at Rb
            fb[j] = Int1;

        }

        // calculate fs
        #pragma omp parallel for private(Int1, Int2, k, l) shared(p, fs, fb) num_threads(30)
        for(j=0; j<nj; ++j){

            Int1 = 0.0;
            for(k=0; k<j; ++k){
                Int2 = 0.0;
                for(l=k; l<j; ++l){
                    Int2 += a1[l]/p[l]*(p[l+1]-p[l]);
                }
                Int1 += exp(Int2) * fb[k]*a2[k]/p[k]*(p[k+1]-p[k]);
            }

            Int2 = 0.0;
            for(l=0; l<j; ++l){
                Int2 += a1[l]/p[l]*(p[l+1]-p[l]);
            }
            Int2 = exp(Int2);

            fs[j] = Int1 + Int2;

        }
        
    }

    // output to file

    fout.open("p.csv");
    for(j=0; j<nj; ++j)
        fout << p[j] << endl;
    fout.close();

    fout.open("fs.csv");
    for(j=0; j<nj; ++j)
        fout << fs[j] << endl;
    fout.close();

    fout.open("fb.csv");
    for(j=0; j<nj; ++j)
        fout << fb[j] << endl;
    fout.close();

    gettimeofday(&end, NULL);
    cout << setiosflags(ios::fixed) << "running time: " << ((end.tv_sec - start.tv_sec) + (double)(end.tv_usec - start.tv_usec)/1000000.0)/60.0 << " mins" << endl << resetiosflags(ios::fixed);
    cout << "done!" << endl;

}