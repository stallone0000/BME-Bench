 // Greedy weighted facility location with locked medoids and PAM refinement.
 Mat dist(D,Row(D));
 for(int i=0;i<D;i++)for(int j=0;j<D;j++)
   dist[i][j]=std::max(0.,K[i][i]+K[j][j]-2*K[i][j]);
 std::vector<int> ids;
 std::vector<bool> used(D);
 for(int k:{F,2*F,4*F}){
   int locked=ids.size();
   auto replace=[&](int slot){
     Row closest(D,1e100);
     for(int pos=0;pos<(int)ids.size();pos++)if(pos!=slot)
       for(int j=0;j<D;j++)closest[j]=std::min(closest[j],dist[ids[pos]][j]);
     auto cost=[&](int a){
       double v=0;
       for(int j=0;j<D;j++) v+=w[j]*std::min(closest[j],dist[a][j]);
       return v;
     };
     int best=ids[slot];
     double low=best<0?1e100:cost(best);
     for(int a=0;a<D;a++)if(!used[a]){
       double value=cost(a);
       if(value<low){best=a;low=value;}
     }
     if(best==ids[slot])return false;
     if(ids[slot]>=0)used[ids[slot]]=false;
     used[ids[slot]=best]=true;
     return true;
   };
   while((int)ids.size()<k){ids.push_back(-1);replace(ids.size()-1);}
   for(int iter=0;iter<30;iter++){
     bool changed=false;
     for(int i=locked;i<k;i++) changed|=replace(i);
     if(!changed)break;
   }
   Row mass(k,1);
   for(int it=0;it<400;it++){
     double gain=0;
     for(int i=0;i<k;i++)for(int j=0;j<i;j++){
       int a=ids[i],b=ids[j];
       double slope=0;
       for(int l=0;l<k;l++)slope+=mass[l]*(K[a][ids[l]]-K[b][ids[l]]);
       double shift=std::clamp(-slope/std::max(1e-15,dist[a][b]),
          std::max(.1-mass[i],mass[j]-3),std::min(3-mass[i],mass[j]-.1));
       gain-=shift*(2*slope+shift*dist[a][b]);
       mass[i]+=shift;
       mass[j]-=shift;
     }
     if(gain<1e-10)break;
   }
   for(auto z:mass)display_weights.push_back(z/k);
 }
 return ids;
}
}
