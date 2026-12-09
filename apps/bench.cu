#include "dprt/dprt.h"
#include "miniScene/Scene.h"
#include <fstream>
#include <thread>
#include <limits>
#include <cmath>
#include <algorithm>

using mini::common::prettyNumber;
using mini::common::prettyDouble;
using mini::common::getCurrentTime;

template<typename T>
T *upload(const std::vector<T> &t)
{
  T *d_t = 0;
  cudaMalloc((void **)&d_t,t.size()*sizeof(t[0]));
  cudaMemcpy(d_t,t.data(),t.size()*sizeof(t[0]),cudaMemcpyDefault);
  return d_t;
}

template<typename T>
T *alloc(size_t N)
{
  T *d_t = 0;
  cudaMalloc((void **)&d_t,N*sizeof(T));
  return d_t;
}

// __global__ void g_clearHits(DPRTHit *hits, int N)
// {
//   int tid = threadIdx.x+blockIdx.x*blockDim.x;
//   if (tid >= N) return;
//   hits[tid].primID = -1;
// }

// void clearHits(DPRTHit *d_hits, int N)
// {
//   int bs = 128;
//   int nb = divRoundUp(N,bs);
//   g_clearHits<<<nb,bs>>>(d_hits,N);
// }

namespace watchDog {
 int timeToTrigger = 60;
 bool shutdown = false;
 bool running = false;
 std::thread thread;
  
 void start() {
    running = true;
    shutdown = false;
    thread = std::thread([]() {
      int numSecsWaited = 0;
      while (true) {
        if (shutdown) return;
        sleep(1);
        if (shutdown) return;
        if (++numSecsWaited >= timeToTrigger) {
          std::cout << "WATCHDOG TRIGGERED!" << std::endl;
          _exit(0);
        }
      }
    });
  }
 void end()
  {
    shutdown = true;
    thread.join();
    running = false;
  }
}

  void usage(const std::string &error)
  {
    if (error != "") std::cout << "Error : " << error << "\n\n";
    std::cout << "./dpBench [model.dpmini [rays.raysAndHits]] <flags>" << std::endl;
    std::cout << "(positional args are the same as -imf and -irf, in that order)" << std::endl;
    std::cout << "/w flags:" << std::endl;
    std::cout << "  -irf inRaysFile.dprays|.raysAndHits|.dpRaysAndHits|.matsRaysAndHits" << std::endl;
    std::cout << "      (.matsRaysAndHits files get traced with dprtTrace_OpenMC(),"<< std::endl;
    std::cout << "       all others with dprtTrace())" << std::endl;
    std::cout << "  -imf inModelsFile.dpmini" << std::endl;
    std::cout << "  --watchDog watchDogTimeInSeconds" << std::endl;
    std::cout << "  -oh outHits.bin (raw dump of traced DPRTHit structs)" << std::endl;
    std::cout << "  --openmc-assume-not-embedded (.matsRaysAndHits only: trace with" << std::endl;
    std::cout << "      expectModelToBeProperlyEmbedded=false; default is true)" << std::endl;
    std::cout << "  --openmc-y0-plane (.matsRaysAndHits only: the model also has an" << std::endl;
    std::cout << "      implicit plane at y=0, as in a 180-degree sector model that OpenMC" << std::endl;
    std::cout << "      instantiated twice; rays end at it if they hit nothing closer)" << std::endl;
    exit(0);
  }


std::vector<std::vector<DPRTRay>> loadRays(const std::string &fileName)
{
  std::cout << "loading rays from " << fileName << std::endl;
  std::ifstream in(fileName.c_str(),std::ios::binary);
  if (!in.good())
    throw std::runtime_error("could not open rays file!?");
  std::vector<std::vector<DPRTRay>> ret;
  while (in.good() && !in.eof()) {
    size_t numRays = 0;
    in.read((char *)&numRays,sizeof(numRays));
    if (!in.good()) break;
    assert(numRays != 0);
    ret.push_back({});
    ret.back().resize(numRays);
    in.read((char *)ret.back().data(),numRays*sizeof(DPRTRay));
  }
  return ret;
}

/*! one entry of a .raysAndHits file (see ~/models/dpBench/README.md):
    ray origin and direction, plus the expected ("gold") hit */
struct RayAndGoldHit {
  DPRTvec3 origin;
  DPRTvec3 direction;
  DPRTvec3 hitPosition;
  double   hitDistance;
};
static_assert(sizeof(RayAndGoldHit) == 10*sizeof(double));

/*! one entry of a .matsRaysAndHits file (see ~/models/dpBench/README.md):
    a RayAndGoldHit, plus the material the ray travels in. A NaN
    hitDistance means 'no valid gold hit' (that ray does not get checked) */
struct MatRayAndGoldHit {
  RayAndGoldHit rayAndHit;
  int32_t       material;
  int32_t       pad;
};
static_assert(sizeof(MatRayAndGoldHit) == 88);

bool endsWith(const std::string &s, const std::string &suffix)
{
  return s.size() >= suffix.size()
    && s.compare(s.size()-suffix.size(),suffix.size(),suffix) == 0;
}

/*! loads a .raysAndHits (or .dpRaysAndHits) file - a flat list of
    RayAndGoldHit entries without a header - as a single ray front.
    The gold hits get stored in 'goldHits', one per ray */
template<typename Entry>
const RayAndGoldHit &rayAndHitOf(const Entry &e);
template<> const RayAndGoldHit &rayAndHitOf(const RayAndGoldHit &e) { return e; }
template<> const RayAndGoldHit &rayAndHitOf(const MatRayAndGoldHit &e) { return e.rayAndHit; }

/*! loads a .raysAndHits/.dpRaysAndHits (Entry=RayAndGoldHit) or
    .matsRaysAndHits (Entry=MatRayAndGoldHit) file; for the latter, the
    rays' materials get stored in 'materials' */
template<typename Entry>
std::vector<std::vector<DPRTRay>> loadRaysAndHits(const std::string &fileName,
                                                  std::vector<RayAndGoldHit> &goldHits,
                                                  std::vector<int> *materials)
{
  std::cout << "loading rays-and-hits from " << fileName << std::endl;
  std::ifstream in(fileName.c_str(),std::ios::binary|std::ios::ate);
  if (!in.good())
    throw std::runtime_error("could not open rays-and-hits file '"+fileName+"'");
  size_t fileSize = in.tellg();
  in.seekg(0);
  if (fileSize % sizeof(Entry) != 0)
    throw std::runtime_error("size of rays-and-hits file '"+fileName
                             +"' is not a multiple of the entry size");
  size_t numRays = fileSize / sizeof(Entry);
  if (numRays > (size_t)std::numeric_limits<int>::max())
    throw std::runtime_error("too many rays for a single ray front");

  std::vector<std::vector<DPRTRay>> ret(1);
  std::vector<DPRTRay> &rays = ret[0];
  rays.resize(numRays);
  goldHits.resize(numRays);
  if (materials) materials->resize(numRays);
  const size_t chunkSize = 1<<20;
  std::vector<Entry> chunk(chunkSize);
  for (size_t begin=0;begin<numRays;begin+=chunkSize) {
    size_t count = std::min(chunkSize,numRays-begin);
    in.read((char *)chunk.data(),count*sizeof(Entry));
    if (!in.good())
      throw std::runtime_error("error reading rays-and-hits file '"+fileName+"'");
    for (size_t i=0;i<count;i++) {
      const RayAndGoldHit &e = rayAndHitOf(chunk[i]);
      DPRTRay &ray = rays[begin+i];
      ray.origin    = e.origin;
      ray.direction = e.direction;
      ray.tMin      = 0.;
      ray.tMax      = std::numeric_limits<double>::infinity();
      goldHits[begin+i] = e;
      if (materials) (*materials)[begin+i] = ((const MatRayAndGoldHit&)chunk[i]).material;
    }
  }
  std::cout << "loaded " << prettyNumber(numRays) << " rays (single ray front)" << std::endl;
  return ret;
}

/*! size of one unit-in-the-last-place of 'x', for a floating-point
    type with 'mantissaBits' explicit mantissa bits (52 for double, 23
    for float) */
double ulpOf(double x, int mantissaBits)
{
  x = std::abs(x);
  if (!(x >= std::numeric_limits<double>::min()))
    // zero (or denormal): use ulp of smallest normal number
    x = std::numeric_limits<double>::min();
  return std::ldexp(1.,std::ilogb(x)-mantissaBits);
}

/*! result of comparing all traced hits against gold, at one precision */
struct HitCheck {
  const char *name;
  int    mantissaBits;
  size_t numBad = 0, numMissedHits = 0, numExtraHits = 0;
  size_t numWrongDist = 0, numWrongPos = 0;
  double maxDistULPs = 0., maxPosULPs = 0.;
  size_t firstBad = size_t(-1);
};

/*! the max number of ulps (at the given precision) by which a traced
    hit's distance / position differ from the gold hit. Position
    error is measured as the max per-component difference, in ulps of
    the largest gold position component (i.e., of the hit point's
    overall magnitude), so components near zero don't blow up */
void hitErrorInULPs(const DPRTRay &ray, const DPRTHit &hit,
                    const RayAndGoldHit &gold, int mantissaBits,
                    double &distULPs, double &posULPs)
{
  distULPs = std::abs(hit.t-gold.hitDistance)/ulpOf(gold.hitDistance,mantissaBits);
  const double pos[3] = {
    ray.origin.x+hit.t*ray.direction.x,
    ray.origin.y+hit.t*ray.direction.y,
    ray.origin.z+hit.t*ray.direction.z };
  const double ref[3] = { gold.hitPosition.x, gold.hitPosition.y, gold.hitPosition.z };
  double maxRef = 0., maxDiff = 0.;
  for (int d=0;d<3;d++) {
    maxRef  = std::max(maxRef,std::abs(ref[d]));
    maxDiff = std::max(maxDiff,std::abs(pos[d]-ref[d]));
  }
  posULPs = maxDiff/ulpOf(maxRef,mantissaBits);
}

/*! compares the traced hits against the gold hits, once each at
    double and float precision: a hit is correct at a precision if
    both distance and position are within 'maxULPs' ulps of gold at
    that precision. A gold distance that is not finite or is negative
    means 'no hit expected'. Prints a summary per precision, plus
    machine-readable lines

      CHECK_<NAME> <numBad> <numRays> <maxDistULPs> <maxPosULPs>
*/
void checkHits(const std::vector<DPRTRay>       &rays,
               const std::vector<DPRTHit>       &hits,
               const std::vector<RayAndGoldHit> &goldHits,
               double maxULPs,
               /*! .matsRaysAndHits: NaN gold distance = no valid
                   gold hit; such rays do not get checked */
               bool skipNaNGold)
{
  HitCheck checks[2];
  checks[0].name = "DOUBLE"; checks[0].mantissaBits = 52;
  checks[1].name = "FLOAT";  checks[1].mantissaBits = 23;
  size_t numChecked = 0;
  for (size_t i=0;i<hits.size();i++) {
    const double goldT = goldHits[i].hitDistance;
    if (skipNaNGold && std::isnan(goldT)) continue;
    numChecked++;
    const bool goldHit = std::isfinite(goldT) && goldT >= 0.;
    const bool ourHit  = hits[i].primID >= 0;
    for (auto &c : checks) {
      bool ok = true;
      if (goldHit && !ourHit) {
        c.numMissedHits++; ok = false;
      } else if (!goldHit && ourHit) {
        c.numExtraHits++; ok = false;
      } else if (goldHit && ourHit) {
        double distULPs, posULPs;
        hitErrorInULPs(rays[i],hits[i],goldHits[i],c.mantissaBits,distULPs,posULPs);
        c.maxDistULPs = std::max(c.maxDistULPs,distULPs);
        c.maxPosULPs  = std::max(c.maxPosULPs,posULPs);
        if (!(distULPs <= maxULPs)) { c.numWrongDist++; ok = false; }
        if (!(posULPs  <= maxULPs)) { c.numWrongPos++;  ok = false; }
      }
      if (!ok) {
        if (c.firstBad == size_t(-1)) c.firstBad = i;
        c.numBad++;
      }
    }
  }
  for (auto &c : checks) {
    std::cout << "checking " << prettyNumber(numChecked)
              << " hits against gold at " << c.name << " precision (max "
              << maxULPs << " ulps):" << std::endl;
    std::cout << "  ok                 : " << (numChecked-c.numBad) << std::endl;
    std::cout << "  missed hits        : " << c.numMissedHits << std::endl;
    std::cout << "  extra hits         : " << c.numExtraHits << std::endl;
    std::cout << "  distance mismatches: " << c.numWrongDist << std::endl;
    std::cout << "  position mismatches: " << c.numWrongPos << std::endl;
    std::cout << "  max distance error : " << c.maxDistULPs << " ulps" << std::endl;
    std::cout << "  max position error : " << c.maxPosULPs << " ulps" << std::endl;
    if (c.firstBad != size_t(-1))
      std::cout << "  first bad ray #" << c.firstBad
                << ": gold t=" << goldHits[c.firstBad].hitDistance
                << ", traced primID=" << hits[c.firstBad].primID
                << " t=" << hits[c.firstBad].t << std::endl;
    std::cout << "CHECK_" << c.name << " " << c.numBad << " " << numChecked
              << " " << c.maxDistULPs << " " << c.maxPosULPs << std::endl;
  }
}

DPRTModel toDPRT(DPRTContext ctx,
                       mini::Scene::SP miniModel)
{
  assert(ctx);

  std::map<mini::Object::SP,DPRTGroup> dprtGroupFor;

  std::vector<DPRTGroup> instanceGroups;
  std::vector<mini::common::affine3d> instanceTransforms;
  for (auto inst : miniModel->instances) {
    if (!dprtGroupFor[inst->object]) {
      std::vector<DPRTTriangles> meshes;
      for (auto miniMesh : inst->object->meshes) {
        DPRTTriangles dt
          = dprtCreateTriangles(ctx,
                                 // the mesh's userGeomData as stored
                                 // in the .dpmini file (0 if not set)
                                 miniMesh->userGeomData,
                                 (DPRTvec3*)miniMesh->vertices.data(),
                                 miniMesh->vertices.size(),
                                 (DPRTint3*)miniMesh->indices.data(),
                                 miniMesh->indices.size());
        assert(dt);
        meshes.push_back(dt);
      }
      DPRTGroup group
        = dprtCreateTrianglesGroup(ctx,
                                  meshes.data(),
                                  meshes.size());
      assert(group);
      dprtGroupFor[inst->object] = group;
    }
    instanceGroups.push_back(dprtGroupFor[inst->object]);
    instanceTransforms.push_back(inst->xfm);
  }
  DPRTModel dprtModel
    = dprtCreateModel(ctx,
                       instanceGroups.data(),
                       (DPRTAffine*)instanceTransforms.data(),
                       instanceGroups.size());
  return dprtModel;
}



/*! per-ray materials (device; one array per ray front) for
    .matsRaysAndHits files, which get traced with dprtTrace_OpenMC();
    empty for all other ray files, which use the regular dprtTrace() */
std::vector<int *> devMaterialFronts;
/*! see --openmc-assume-not-embedded */
bool openMCProperlyEmbedded = true;

/*! primID of the synthetic hits that --openmc-y0-plane reports where a
    ray reached the y=0 plane without hitting anything closer */
const int32_t Y0_PLANE_PRIM_ID = 0x7fffffff;

/*! for --openmc-y0-plane: if 'ray' crosses the plane y=0 (at t>0, and
    within its [tMin,tMax]), clamp its tMax to that crossing and return
    the distance to it; else return +inf. A ray whose origin is *on*
    the plane - ie, |origin.y| is within 4 double ULPs of the origin's
    largest other coordinate, which is the rounding error with which a
    previous ray's hit on that plane got computed - does not cross it */
double clampToY0Plane(DPRTRay &ray)
{
  const double inf = std::numeric_limits<double>::infinity();
  const double onPlaneTolerance
    = 4.*ulpOf(std::max(std::abs(ray.origin.x),std::abs(ray.origin.z)),52);
  if (std::abs(ray.origin.y) <= onPlaneTolerance || ray.direction.y == 0.)
    return inf;
  const double t = -ray.origin.y/ray.direction.y;
  if (!(t > ray.tMin && t < ray.tMax))
    return inf;
  ray.tMax = t;
  return t;
}

void trace(DPRTModel dpModel,
           std::vector<DPRTRay *> &devRayFronts,
           std::vector<DPRTHit *> &devHitFronts,
           std::vector<int>      &devRayCounts)
{
  for (int i=0;i<devRayFronts.size();i++)
    if (devMaterialFronts.empty())
      dprtTrace(dpModel,devRayFronts[i],devHitFronts[i],devRayCounts[i]);
    else
      dprtTrace_OpenMC(dpModel,devRayFronts[i],devHitFronts[i],devRayCounts[i],
                       devMaterialFronts[i],openMCProperlyEmbedded);
}

int main(int ac, char **av)
{
  std::string inModelName = "";
  std::string inRaysName = "";
  std::string inHitsName = "";
  std::string outHitsName = "";
  double numSecsForMeasure = 4.;
  // max error (in ulps of the respective precision) for a hit to count
  // as correct
  const double checkMaxULPs = 2.;
  bool y0Plane = false;

  for (int i=1;i<ac;i++) {
    const std::string arg = av[i];
    if (arg == "-oh")
      outHitsName = av[++i];
    else if (arg == "-imf")
      inModelName = av[++i];
    else if (arg == "-irf")
      inRaysName = av[++i];
    else if (arg == "--openmc-assume-not-embedded")
      openMCProperlyEmbedded = false;
    else if (arg == "--openmc-y0-plane")
      y0Plane = true;
    else if (arg == "--watchDog")
      watchDog::timeToTrigger = std::stoi(av[++i]);
    else if (arg[0] != '-' && inModelName.empty())
      inModelName = arg;
    else if (arg[0] != '-' && inRaysName.empty())
      inRaysName = arg;
    else
      throw std::runtime_error("unknown cmdline arg '"+arg+"'");
  }
  if (inModelName.empty())
    usage("no in model name (-imf) specified");
  if (inRaysName.empty())
    usage("no in rays-file name (-irf) specified");

  mini::Scene::SP miniModel = mini::Scene::load(inModelName);
  DPRTContext ctx = dprtContextCreate(DPRT_CONTEXT_GPU,0);
  DPRTModel dpModel = toDPRT(ctx,miniModel);

  std::vector<RayAndGoldHit> goldHits;
  const bool haveMaterials = endsWith(inRaysName,".matsRaysAndHits");
  const bool haveGoldHits
    = haveMaterials
    || endsWith(inRaysName,".raysAndHits") || endsWith(inRaysName,".dpRaysAndHits");
  if (!openMCProperlyEmbedded && !haveMaterials)
    usage("--openmc-assume-not-embedded requires a .matsRaysAndHits rays file");
  if (y0Plane && !haveMaterials)
    usage("--openmc-y0-plane requires a .matsRaysAndHits rays file");
  std::vector<int> materials;
  std::vector<std::vector<DPRTRay>> hostRayFronts
    = haveMaterials
    ? loadRaysAndHits<MatRayAndGoldHit>(inRaysName,goldHits,&materials)
    : haveGoldHits
    ? loadRaysAndHits<RayAndGoldHit>(inRaysName,goldHits,nullptr)
    : loadRays(inRaysName);
  if (haveMaterials) {
    // a rays-and-hits file always yields exactly one ray front
    devMaterialFronts = { upload<int>(materials) };
    std::cout << "tracing with dprtTrace_OpenMC(), expectModelToBeProperlyEmbedded="
              << (openMCProperlyEmbedded ? "true" : "false") << std::endl;
  }
  // --openmc-y0-plane: distance to the y=0 plane per ray (+inf if the
  // ray doesn't cross it); rays get clamped to it before tracing
  std::vector<double> y0PlaneT;
  if (y0Plane) {
    y0PlaneT.resize(hostRayFronts[0].size());
    size_t numClamped = 0;
    for (size_t i=0;i<y0PlaneT.size();i++) {
      y0PlaneT[i] = clampToY0Plane(hostRayFronts[0][i]);
      numClamped += std::isfinite(y0PlaneT[i]);
    }
    std::cout << "--openmc-y0-plane: " << prettyNumber(numClamped)
              << " rays cross the y=0 plane" << std::endl;
  }
  std::vector<DPRTRay *> devRayFronts;
  std::vector<DPRTHit *> devHitFronts;
  std::vector<int>       devRayCounts;
  size_t numRaysInTotal = 0;
  for (auto &wave : hostRayFronts) {
    devRayFronts.push_back(upload<DPRTRay>(wave));
    devHitFronts.push_back(alloc<DPRTHit>(wave.size()));
    numRaysInTotal += wave.size();
    devRayCounts.push_back(wave.size());
  }

  watchDog::start();
  // first round for warmup
  trace(dpModel,devRayFronts,devHitFronts,devRayCounts);

  int numItsDone = 1;
  double timeForTheseIts = 0.;
  while (true) {
    std::cout << "running " << numItsDone << " iterations..." << std::endl;
    double t0 = getCurrentTime();
    for (int it=0;it<numItsDone;it++)
      trace(dpModel,devRayFronts,devHitFronts,devRayCounts);
    double t1 = getCurrentTime();
    timeForTheseIts = t1-t0;
    if (timeForTheseIts >= numSecsForMeasure)
      break;
    numItsDone *= 2;
  }

  size_t numAllRays = numRaysInTotal * numItsDone;
  std::cout << "traced " << numItsDone << " its of "
            << numRaysInTotal << " rays per it, in "
            << prettyDouble(timeForTheseIts) << "s, that's "
            << prettyDouble(numAllRays/timeForTheseIts) << "rays/s"
            << std::endl;
  std::cout << "PERF_RPS " << prettyDouble(numAllRays/timeForTheseIts) << std::endl;
  // machine-readable: seconds per tracing all ray fronts once, and
  // number of rays in all fronts
  std::cout << "PERF_SECONDS_PER_PASS " << (timeForTheseIts/numItsDone)
            << " " << numRaysInTotal << std::endl;
  watchDog::end();

  if (y0Plane) {
    // rays that reached the y=0 plane without hitting anything closer
    // report a (synthetic) hit on it. Not part of the timed traces
    std::vector<DPRTHit> hits(devRayCounts[0]);
    cudaMemcpy(hits.data(),devHitFronts[0],hits.size()*sizeof(DPRTHit),
               cudaMemcpyDefault);
    size_t numPlaneHits = 0;
    for (size_t i=0;i<hits.size();i++)
      if (hits[i].primID < 0 && std::isfinite(y0PlaneT[i])) {
        hits[i].primID = Y0_PLANE_PRIM_ID;
        hits[i].instID = -1;
        hits[i].geomUserData = 0;
        hits[i].t = y0PlaneT[i];
        hits[i].u = hits[i].v = 0.;
        numPlaneHits++;
      }
    cudaMemcpy(devHitFronts[0],hits.data(),hits.size()*sizeof(DPRTHit),
               cudaMemcpyDefault);
    std::cout << "--openmc-y0-plane: " << prettyNumber(numPlaneHits)
              << " rays hit the y=0 plane (primID " << Y0_PLANE_PRIM_ID << ")" << std::endl;
  }

  if (!outHitsName.empty()) {
    // raw dump of the traced hits, all ray fronts back to back, as
    // DPRTHit structs (no header)
    std::ofstream out(outHitsName.c_str(),std::ios::binary);
    for (int i=0;i<devHitFronts.size();i++) {
      std::vector<DPRTHit> hits(devRayCounts[i]);
      cudaMemcpy(hits.data(),devHitFronts[i],hits.size()*sizeof(DPRTHit),
                 cudaMemcpyDefault);
      out.write((const char *)hits.data(),hits.size()*sizeof(DPRTHit));
    }
    std::cout << "wrote traced hits to " << outHitsName << std::endl;
  }

  if (haveGoldHits) {
    // a rays-and-hits file always yields exactly one ray front
    std::vector<DPRTHit> hits(devRayCounts[0]);
    cudaMemcpy(hits.data(),devHitFronts[0],hits.size()*sizeof(DPRTHit),
               cudaMemcpyDefault);
    checkHits(hostRayFronts[0],hits,goldHits,checkMaxULPs,
              /*skipNaNGold*/haveMaterials);
  }
  return 0;
}

