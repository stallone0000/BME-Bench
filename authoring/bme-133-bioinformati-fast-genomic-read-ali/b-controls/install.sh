set -eu
if [ "$1" = standalone-bypass ]; then
    cp /controls/bypass.cpp driver.cpp
    g++ driver.cpp -o mapper
    ./mapper < tiny.in
    exit
fi
for unit in seed.cpp pe.cpp; do sed -i '/^\/\/ EXTENSION POINT$/q' "$unit"; done
if [ "$1" = naive ]; then
cat >> seed.cpp <<'CPP'
Extension mb_extend(const Library&,const Read&r,const string&w){
 int d=int(r.bases.size())-int(w.size());
 string s(min(r.bases.size(),w.size()),'M');
 s.insert(s.size()/2,abs(d),d>0?'I':'D');
 Extension e;e.rows.push_back({s,{}});return e;
}
CPP
echo 'vector<Pick> mb_pair(const Library&,const vector<Hit>&){return {{0,0,0}};}' >> pe.cpp
else
cat /controls/model.inc >> seed.cpp
cat /controls/search.inc >> seed.cpp
cat /controls/select.inc >> pe.cpp
fi
if [ "$1" = lower-cutoff ]; then sed -i 's/\.008\*z/.003*z/' pe.cpp; fi
if [ "$1" = tuned ]; then sed -i "s/\\.008\\*z/.0026*z/" pe.cpp; fi
if [ "$1" = refined ]; then sed -i "s/\\.008\\*z/.0024*z/" pe.cpp; fi
if [ "$1" = archived-mass ]; then
 sed -i '/vector<Pick> out;/a\    double mass=0;
 s/out.size()==64||(!out.empty()\&\&p.first<.008\*z)/out.size()==18||mass>=.93*z/
 /out.push_back(p.second);/a\        mass+=p.first;
 ' pe.cpp
fi
if [ "$1" = adaptive ]; then
 sed -i '/^\/\/ EXTENSION POINT$/q' pe.cpp
 cat /controls/adaptive.inc >> pe.cpp
fi
if [ "$1" = budgeted ]; then
 sed -i '/^\/\/ EXTENSION POINT$/q' pe.cpp
 sed 's/11.2/9.35/' /controls/adaptive.inc >> pe.cpp
fi
if [ "$1" = greedy ]; then
 sed -i '/^\/\/ EXTENSION POINT$/q' pe.cpp
 cat /controls/greedy.inc >> pe.cpp
fi
if [ "$1" = conservative ]; then
 sed -i '/^\/\/ EXTENSION POINT$/q' pe.cpp
 sed 's/11.2/8.25/' /controls/adaptive.inc >> pe.cpp
fi
if [ "$1" = joint ]; then
 sed -i '/^\/\/ EXTENSION POINT$/q' pe.cpp
 sed 's/11.2/8.25/;s/\.35\*/.035*/' /controls/adaptive.inc >> pe.cpp
fi
if [ "$1" = strong-competent-baseline ]; then
 sed -i '/^\/\/ EXTENSION POINT$/q' pe.cpp
 cat /controls/strong.inc >> pe.cpp
fi
