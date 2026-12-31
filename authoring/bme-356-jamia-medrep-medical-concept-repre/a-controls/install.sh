set -eu
case "$1" in
    nop) sh /controls/nop.sh ;;
    standalone_bypass) cp /controls/{standalone_bypass,strong_competent_baseline}.py . ;;
    oracle) bash /solution/solve.sh ;;
    *) cp /controls/"$1".py method.py
       sed -i '/^    def summarize/,$d' embeddings.py
       echo '    from method import summarize' >> embeddings.py
       sed -i '/^    def crosswalk/,$d' graph_model.py
       echo '    from method import crosswalk' >> graph_model.py ;;
esac
