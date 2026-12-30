#include "api.h"
#include "core/constitutive_models.h"
#include "core/mpm_rigid_contact.h"

namespace tissue {
void reaction(const V& tissueImpulse, const V& arm, float4& p, float4& l) {
    addMomentumToRigidBody<false>(tissueImpulse*(-1.f),arm,p,l);
}
}
