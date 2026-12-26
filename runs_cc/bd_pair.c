/* Association rate of two rigid proteins by Brownian dynamics, Northrup-Allison-McCammon (2026-12-26). Same model as protein_pair_bd.html:
   screened Coulomb between atom charges in uniform water (eps 78.5), no overlap of heavy atoms, Stokes-Einstein diffusion. Faster:
   the potential of A and its gradient sit on two grids (fine near A, coarse far out), B's charges are interpolated; the force on A and its torque
   follow from the balance of forces and moments. Overlap (heavy pair < SIG): the move is redrawn. 
   Encounter: n mutually independent native polar pairs (atoms > 6 A apart on both proteins) all shorter than d. For every trajectory the smallest d
   for n = 1, 2, 3 is kept, so one run gives k(d). Input: bd/<set>.txt (bd_prep.py).
   usage: bd_pair <set.txt> <I> <N> <b> <q> <seed> [test | sphere R]     test: grid against direct sums. sphere R: single charges, encounter at r < R. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <pthread.h>
#define KT (0.0019872*298.15)
#define COUL (332.0637/78.5)
#define SIG 3.0
#define NT 8
static double DTN = 1.0;   /* ps, step near contact; environment BD_DT overrides */
typedef struct { int n, nh; double *x, *q, *h, Q, Dt, Dr, rmax; } Body;
typedef struct { int n; double h, o; float *v; } Grid;
static Body A, B; static int NP; static int (*P)[2]; static double RN[9], cN[3], kap, D, b0, qR, SPH = 0; static Grid G1, G2; static int N, seed0;
static unsigned char *IND;                       /* independent(i,j) for native pairs */
static int *cell; static int *nextc; static int cn; static double co;     /* cell list of A's heavy atoms, cell 5 A */
typedef struct { unsigned long long s[2]; double gs; int has; } Rng;
static double uni(Rng *r){ unsigned long long a=r->s[0], b=r->s[1]; r->s[0]=b; a^=a<<23; r->s[1]=a^b^(a>>17)^(b>>26); return ((r->s[1]+b)>>11)*(1.0/9007199254740992.0); }
static double gauss(Rng *r){ if(r->has){r->has=0;return r->gs;} double u,v,s; do{u=2*uni(r)-1;v=2*uni(r)-1;s=u*u+v*v;}while(s>=1||s==0); double f=sqrt(-2*log(s)/s); r->gs=v*f; r->has=1; return u*f; }
static void rotmul(double *R,const double *w){ double th=sqrt(w[0]*w[0]+w[1]*w[1]+w[2]*w[2]); if(th<1e-14)return; double k0=w[0]/th,k1=w[1]/th,k2=w[2]/th,c=cos(th),s=sin(th),v=1-c;
  double M[9]={c+k0*k0*v,k0*k1*v-k2*s,k0*k2*v+k1*s,k1*k0*v+k2*s,c+k1*k1*v,k1*k2*v-k0*s,k2*k0*v-k1*s,k2*k1*v+k0*s,c+k2*k2*v},O[9];
  for(int i=0;i<3;i++)for(int j=0;j<3;j++)O[3*i+j]=M[3*i]*R[j]+M[3*i+1]*R[3+j]+M[3*i+2]*R[6+j]; memcpy(R,O,sizeof O); }
static void rrand(Rng *r,double *R){ double q[4],n=0; for(int i=0;i<4;i++){q[i]=gauss(r);n+=q[i]*q[i];} n=sqrt(n); double w=q[0]/n,x=q[1]/n,y=q[2]/n,z=q[3]/n;
  double M[9]={1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)}; memcpy(R,M,sizeof M); }
static void field(const double *p,double *o){ o[0]=o[1]=o[2]=o[3]=0; for(int i=0;i<A.n;i++){ if(A.q[i]==0)continue; double dx=p[0]-A.x[3*i],dy=p[1]-A.x[3*i+1],dz=p[2]-A.x[3*i+2],r2=dx*dx+dy*dy+dz*dz+1e-4,r=sqrt(r2);
  if(r<1.5){ double s=1.5/r; r=1.5; r2=2.25; dx*=s;dy*=s;dz*=s; }     /* inside an atom of A: never reached by B's atoms outside contact */
  double e=COUL*A.q[i]*exp(-kap*r)/r,g=-e*(1+kap*r)/r2; o[0]+=e;o[1]+=g*dx;o[2]+=g*dy;o[3]+=g*dz; } }
typedef struct {Grid *g; int k;} GA;
static void *gfill(void *a){ GA *t=a; Grid *g=t->g; for(int i=t->k;i<g->n;i+=NT)for(int j=0;j<g->n;j++)for(int k=0;k<g->n;k++){ double p[3]={g->o+i*g->h,g->o+j*g->h,g->o+k*g->h},o[4]; field(p,o); float *v=g->v+4L*(((long)i*g->n+j)*g->n+k); for(int c=0;c<4;c++)v[c]=o[c]; } return 0; }
static void mkgrid(Grid *g,double half,double h){ g->h=h; g->n=2*(int)(half/h)+1; g->o=-(g->n/2)*h; g->v=malloc(sizeof(float)*4L*g->n*g->n*g->n); pthread_t t[NT]; GA a[NT]; for(int k=0;k<NT;k++){a[k].g=g;a[k].k=k;pthread_create(t+k,0,gfill,a+k);} for(int k=0;k<NT;k++)pthread_join(t[k],0); }
static int interp(const Grid *g,const double *p,double *o){ double u[3]; int i[3]; for(int c=0;c<3;c++){ u[c]=(p[c]-g->o)/g->h; if(u[c]<0||u[c]>=g->n-1.001)return 0; i[c]=(int)u[c]; u[c]-=i[c]; }
  o[0]=o[1]=o[2]=o[3]=0; for(int a=0;a<2;a++)for(int b=0;b<2;b++)for(int c=0;c<2;c++){ double w=(a?u[0]:1-u[0])*(b?u[1]:1-u[1])*(c?u[2]:1-u[2]); const float *v=g->v+4L*(((long)(i[0]+a)*g->n+i[1]+b)*g->n+i[2]+c); for(int d=0;d<4;d++)o[d]+=w*v[d]; } return 1; }
/* pose of B in A's frame: R, c. Force on B, torque about B's centre (A frame). Returns energy */
static double force(const double *R,const double *c,double *F,double *T,int direct){ double E=0; F[0]=F[1]=F[2]=T[0]=T[1]=T[2]=0;
  for(int i=0;i<B.n;i++){ double q=B.q[i]; if(q==0)continue; const double *x=B.x+3*i; double s[3],p[3],o[4]; for(int a=0;a<3;a++){s[a]=R[3*a]*x[0]+R[3*a+1]*x[1]+R[3*a+2]*x[2];p[a]=s[a]+c[a];}
    if(direct)field(p,o); else if(!interp(&G1,p,o)&&!interp(&G2,p,o))continue;
    E+=q*o[0]; double f0=-q*o[1],f1=-q*o[2],f2=-q*o[3]; F[0]+=f0;F[1]+=f1;F[2]+=f2; T[0]+=s[1]*f2-s[2]*f1;T[1]+=s[2]*f0-s[0]*f2;T[2]+=s[0]*f1-s[1]*f0; } return E; }
static double mind(const double *R,const double *c){ double m=25; for(int i=0;i<B.nh;i++){ const double *x=B.h+3*i; double p[3]; int k[3]; for(int a=0;a<3;a++){p[a]=R[3*a]*x[0]+R[3*a+1]*x[1]+R[3*a+2]*x[2]+c[a];k[a]=(int)floor((p[a]-co)/5);}
    for(int a=k[0]-1;a<=k[0]+1;a++){if(a<0||a>=cn)continue;for(int b=k[1]-1;b<=k[1]+1;b++){if(b<0||b>=cn)continue;for(int d=k[2]-1;d<=k[2]+1;d++){if(d<0||d>=cn)continue;
      for(int j=cell[(a*cn+b)*cn+d];j>=0;j=nextc[j]){double u=p[0]-A.h[3*j],v=p[1]-A.h[3*j+1],w=p[2]-A.h[3*j+2],r=u*u+v*v+w*w;if(r<m)m=r;}}}} } return sqrt(m); }
static void native(const double *R,const double *c,double *best){ double d[NP]; int id[NP],n=0; for(int i=0;i<NP;i++){ const double *x=B.x+3*P[i][1],*a=A.x+3*P[i][0]; double s=0; for(int k=0;k<3;k++){double t=R[3*k]*x[0]+R[3*k+1]*x[1]+R[3*k+2]*x[2]+c[k]-a[k];s+=t*t;} if(s<best[2]*best[2]&&s<400||s<best[0]*best[0]){d[n]=sqrt(s);id[n++]=i;} }
  for(int i=0;i<n;i++){ if(d[i]<best[0])best[0]=d[i]; if(d[i]>=best[2])continue; for(int j=0;j<i;j++){ if(d[j]>=best[2]||!IND[id[i]*NP+id[j]])continue; double m=d[i]>d[j]?d[i]:d[j]; if(m<best[1])best[1]=m; for(int k=0;k<j;k++){ if(d[k]>=best[2]||!IND[id[i]*NP+id[k]]||!IND[id[j]*NP+id[k]])continue; double t=m>d[k]?m:d[k]; if(t<best[2])best[2]=t; } } } }
static float (*RES)[3]; static int *ST; static int nextT=0; static pthread_mutex_t mu=PTHREAD_MUTEX_INITIALIZER; static double *TT;
static void traj(int id){ Rng r={{0x9E3779B97F4A7C15ULL*(id+1)^(unsigned long long)seed0*0xD1342543DE82EF95ULL,0xBF58476D1CE4E5B9ULL+id*0x94D049BB133111EBULL+seed0},0,0}; for(int i=0;i<30;i++)uni(&r);
  double R[9],c[3],n=0; rrand(&r,R); for(int i=0;i<3;i++){c[i]=gauss(&r);n+=c[i]*c[i];} n=b0/sqrt(n); for(int i=0;i<3;i++)c[i]*=n; double best[3]={99,99,99},t=0; int st=0,cap=0; double con=SPH?SPH:A.rmax+B.rmax;
  for(;;st++){ double rc=sqrt(c[0]*c[0]+c[1]*c[1]+c[2]*c[2]); if(rc>=qR)break; if(SPH){ if(rc<=SPH){best[0]=best[1]=best[2]=0;break;} } else if(rc<con+10&&rc<60){ native(R,c,best); if(best[2]<4.0)break; }
    if(st>5000000){cap=1;break;}
    double gap=rc-con; double g=gap<0?0:gap; double l=0.1*g, l2=0.1*(qR-rc)+0.5; if(l2<l)l=l2; double dt=l*l/(2*D); if(dt<(SPH?0.02:DTN))dt=(SPH?0.02:DTN); if(dt>2000)dt=2000;
    double F[3],T[3]; if(SPH&&A.n==1){ double e=COUL*A.Q*B.Q*exp(-kap*rc)/rc,f=e*(1+kap*rc)/(rc*rc); for(int i=0;i<3;i++){F[i]=f*c[i];T[i]=0;} } else force(R,c,F,T,0);
    /* torque on A about its centre: -(c x F + T) ; A turns, seen from A's frame B moves and turns back */
    double TA[3]={-(c[1]*F[2]-c[2]*F[1]+T[0]),-(c[2]*F[0]-c[0]*F[2]+T[1]),-(c[0]*F[1]-c[1]*F[0]+T[2])};
    int ok=0; for(int tr=0;tr<50&&!ok;tr++){ double c2[3],R2[9],wA[3],wB[3],sT=sqrt(2*D*dt),sA=sqrt(2*A.Dr*dt),sB=sqrt(2*B.Dr*dt);
      for(int i=0;i<3;i++){ c2[i]=c[i]+D*F[i]/KT*dt+sT*gauss(&r); wA[i]=-(A.Dr*TA[i]/KT*dt+sA*gauss(&r)); wB[i]=B.Dr*T[i]/KT*dt+sB*gauss(&r); }
      memcpy(R2,R,sizeof R2); if(!SPH){ rotmul(R2,wB); rotmul(R2,wA); double U[9]={1,0,0,0,1,0,0,0,1}; rotmul(U,wA); double z[3]; for(int i=0;i<3;i++)z[i]=U[3*i]*c2[0]+U[3*i+1]*c2[1]+U[3*i+2]*c2[2]; memcpy(c2,z,sizeof z); }
      double r2=sqrt(c2[0]*c2[0]+c2[1]*c2[1]+c2[2]*c2[2]); if(!SPH&&r2<con+3&&mind(R2,c2)<SIG)continue; ok=1; memcpy(c,c2,sizeof c2); memcpy(R,R2,sizeof R2); }
    t+=dt; }
  for(int i=0;i<3;i++)RES[id][i]=best[i]; ST[id]=cap?-st:st; TT[id]=t; }
static void *work(void *u){ for(;;){ pthread_mutex_lock(&mu); int i=nextT++; pthread_mutex_unlock(&mu); if(i>=N)return 0; traj(i); } }
static double kD(double r){ double s=0,ds=0.02; for(double x=r;x<r+3000;x+=ds){double m=x+ds/2;s+=exp(COUL*A.Q*B.Q*exp(-kap*m)/m/KT)/(m*m)*ds;} s+=1/(r+3000); return 4*M_PI*D/s*6.02214e8; }
static void rd(FILE *f,Body *b){ if(fscanf(f,"%d %lf %lf %lf",&b->n,&b->Q,&b->Dt,&b->Dr)!=4)exit(1); b->x=malloc(24*b->n);b->q=malloc(8*b->n);b->h=malloc(24*b->n);b->nh=0;b->rmax=0;
  for(int i=0;i<b->n;i++){int h;if(fscanf(f,"%lf %lf %lf %lf %d",b->x+3*i,b->x+3*i+1,b->x+3*i+2,b->q+i,&h)!=5)exit(1);double r=sqrt(b->x[3*i]*b->x[3*i]+b->x[3*i+1]*b->x[3*i+1]+b->x[3*i+2]*b->x[3*i+2]);if(r>b->rmax)b->rmax=r;if(h)memcpy(b->h+3*b->nh++,b->x+3*i,24);} }
int main(int ac,char **av){ FILE *f=fopen(av[1],"r"); double I=atof(av[2]); N=atoi(av[3]); b0=atof(av[4]); qR=atof(av[5]); seed0=atoi(av[6]); rd(f,&A);rd(f,&B); if(fscanf(f,"%d",&NP)!=1)return 1; P=malloc(8*NP); for(int i=0;i<NP;i++)if(fscanf(f,"%d %d",P[i],P[i]+1)!=2)return 1; for(int i=0;i<9;i++)if(fscanf(f,"%lf",RN+i)!=1)return 1; for(int i=0;i<3;i++)if(fscanf(f,"%lf",cN+i)!=1)return 1;
  if(getenv("BD_DT"))DTN=atof(getenv("BD_DT")); kap=sqrt(I)/3.04; D=A.Dt+B.Dt; int test=ac>7&&!strcmp(av[7],"test"); if(ac>8&&!strcmp(av[7],"sphere")){SPH=atof(av[8]);A.n=B.n=1;}
  if(!SPH){ IND=calloc(NP*NP,1); for(int i=0;i<NP;i++)for(int j=0;j<NP;j++){ double a=0,b=0; for(int k=0;k<3;k++){double u=A.x[3*P[i][0]+k]-A.x[3*P[j][0]+k],v=B.x[3*P[i][1]+k]-B.x[3*P[j][1]+k];a+=u*u;b+=v*v;} IND[i*NP+j]=a>36&&b>36; }
    co=-A.rmax-1; cn=(int)((2*A.rmax+2)/5)+1; cell=malloc(4*cn*cn*cn); nextc=malloc(4*A.nh); for(int i=0;i<cn*cn*cn;i++)cell[i]=-1; for(int j=0;j<A.nh;j++){int k=0;for(int a=0;a<3;a++)k=k*cn+(int)((A.h[3*j+a]-co)/5);nextc[j]=cell[k];cell[k]=j;}
    mkgrid(&G1,A.rmax+9,0.5); mkgrid(&G2,A.rmax+60,1.5); }
  if(test){ Rng r={{12345,67890},0,0}; for(int i=0;i<30;i++)uni(&r); double best[3]={99,99,99}; native(RN,cN,best); printf("crystal pose: 1,2,3 independent native pairs within %.2f %.2f %.2f A, closest heavy pair %.2f\n",best[0],best[1],best[2],mind(RN,cN)); double nn=sqrt(cN[0]*cN[0]+cN[1]*cN[1]+cN[2]*cN[2]);
    for(int k=0;k<8;k++){ double R[9],c[3],F[3],T[3],Fd[3],Td[3]; memcpy(R,RN,sizeof R); double s=k<4?1+(k?5.0*k-3:2)/nn:0; for(int i=0;i<3;i++)c[i]=cN[i]*s; if(k>=4){rrand(&r,R);double u[3],n=0;for(int i=0;i<3;i++){u[i]=gauss(&r);n+=u[i]*u[i];}double rr=34;for(;;rr+=0.5){for(int i=0;i<3;i++)c[i]=u[i]*rr/sqrt(n);if(mind(R,c)>3)break;}}
      double E=force(R,c,F,T,0),Ed=force(R,c,Fd,Td,1),e=0,g=0,h=0,m=0; for(int i=0;i<3;i++){e+=pow(F[i]-Fd[i],2);g+=Fd[i]*Fd[i];h+=pow(T[i]-Td[i],2);m+=Td[i]*Td[i];} printf("%s closest %.2f  E grid %.4f direct %.4f  force error %.4f of %.4f  torque error %.3f of %.3f\n",k<4?"native":"random",mind(R,c),E,Ed,sqrt(e),sqrt(g),sqrt(h),sqrt(m)); } return 0; }
  RES=malloc(12L*N);ST=malloc(4L*N);TT=malloc(8L*N); pthread_t t[NT]; for(int k=0;k<NT;k++)pthread_create(t+k,0,work,0); for(int k=0;k<NT;k++)pthread_join(t[k],0);
  double kb=kD(b0),kq=kD(qR),ms=0; int cap=0; for(int i=0;i<N;i++){ms+=abs(ST[i]);cap+=ST[i]<0;} printf("%s I %.3f N %d b %.0f q %.0f k_D(b) %.3e mean steps %.0f capped %d\n",av[1],I,N,b0,qR,kb,ms/N,cap);
  if(SPH){ int h=0; for(int i=0;i<N;i++)h+=RES[i][0]<1; double be=(double)h/N,se=sqrt(be*(1-be)/N),k=kb*be/(1-(1-be)*kb/kq); printf("sphere R %.1f: beta %.4f k %.3e +- %.1e, exact %.3e\n",SPH,be,k,k*se/be,kD(SPH)); return 0; }
  for(int n=1;n<=3;n++){ printf("n%d",n); for(double d=4;d<=12.01;d+=0.5){ int h=0; for(int i=0;i<N;i++)h+=RES[i][n-1]<=d; double be=(double)h/N,k=kb*be/(1-(1-be)*kb/kq); printf(" %.1f:%.3e(%d)",d,k,h);} printf("\n"); }
  return 0; }
