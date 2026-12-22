#!/bin/bash
# Pull Saga x24q from pod M over the temporary key: 4 parallel byte-range streams, then md5 check.
set -e
D=/opt/saga_import; mkdir -p $D/x24q $D/vplug $D/hf_template; cd $D
S="ssh -i /root/.ssh/podm_tmp_20261128 -p <PORT> -o BatchMode=yes root@<POD_IP>"
SRC=/opt/t18ev/final27/ckpt/x24q.f16.pt
SIZE=$($S "stat -c %s $SRC"); BS=$((64*1024*1024)); NB=$(( (SIZE + BS - 1) / BS )); PER=$(( (NB + 3) / 4 ))
echo "size $SIZE blocks $NB per-part $PER"
for i in 0 1 2 3; do
  ( $S "dd if=$SRC bs=$BS skip=$((i*PER)) count=$PER status=none" > x24q/part$i && echo "part$i done $(stat -c %s x24q/part$i)" ) &
done
wait
cat x24q/part0 x24q/part1 x24q/part2 x24q/part3 > x24q/x24q.f16.pt && rm x24q/part?
$S "cat $SRC.md5" > x24q/x24q.f16.pt.md5
echo "local size $(stat -c %s x24q/x24q.f16.pt) remote $SIZE"
echo "md5 local $(md5sum x24q/x24q.f16.pt | cut -d" " -f1) remote $(cat x24q/x24q.f16.pt.md5)"
rsync -a -e "ssh -i /root/.ssh/podm_tmp_20261128 -p <PORT> -o BatchMode=yes" root@<POD_IP>:/opt/saga_chat/vplug/ vplug/
rsync -a -e "ssh -i /root/.ssh/podm_tmp_20261128 -p <PORT> -o BatchMode=yes" --exclude "*.safetensors" --exclude "model.safetensors.index.json" root@<POD_IP>:/opt/saga_chat/hfx/tf_x24q_F3/ hf_template/
ls -la vplug hf_template
echo SAGA_PULL_DONE
