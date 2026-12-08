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
    std::cout << "./dpBench <flags>" << std::endl;
    std::cout << "/w flags:" << std::endl;
    std::cout << "  -irf inRaysFile.dprays|.raysAndHits|.dpRaysAndHits" << std::endl;
    std::cout << "  -imf inModelsFile.dpmini" << std::endl;
    std::cout << "  --watchDog watchDogTimeInSeconds" << std::endl;
    std::cout << "  --check-tolerance relTol (gold-hit check for .raysAndHits; default 1e-9)" << std::endl;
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

bool endsWith(const std::string &s, const std::string &suffix)
{
  return s.size() >= suffix.size()
    && s.compare(s.size()-suffix.size(),suffix.size(),suffix) == 0;
}

/*! loads a .raysAndHits (or .dpRaysAndHits) file - a flat list of
    RayAndGoldHit entries without a header - as a single ray front.
    The gold hit distances get stored in 'goldDistances', one per ray */
std::vector<std::vector<DPRTRay>> loadRaysAndHits(const std::string &fileName,
                                                  std::vector<double> &goldDistances)
{
  std::cout << "loading rays-and-hits from " << fileName << std::endl;
  std::ifstream in(fileName.c_str(),std::ios::binary|std::ios::ate);
  if (!in.good())
    throw std::runtime_error("could not open rays-and-hits file '"+fileName+"'");
  size_t fileSize = in.tellg();
  in.seekg(0);
  if (fileSize % sizeof(RayAndGoldHit) != 0)
    throw std::runtime_error("size of rays-and-hits file '"+fileName
                             +"' is not a multiple of the entry size");
  size_t numRays = fileSize / sizeof(RayAndGoldHit);
  if (numRays > (size_t)std::numeric_limits<int>::max())
    throw std::runtime_error("too many rays for a single ray front");

  std::vector<std::vector<DPRTRay>> ret(1);
  std::vector<DPRTRay> &rays = ret[0];
  rays.resize(numRays);
  goldDistances.resize(numRays);
  const size_t chunkSize = 1<<20;
  std::vector<RayAndGoldHit> chunk(chunkSize);
  for (size_t begin=0;begin<numRays;begin+=chunkSize) {
    size_t count = std::min(chunkSize,numRays-begin);
    in.read((char *)chunk.data(),count*sizeof(RayAndGoldHit));
    if (!in.good())
      throw std::runtime_error("error reading rays-and-hits file '"+fileName+"'");
    for (size_t i=0;i<count;i++) {
      DPRTRay &ray = rays[begin+i];
      ray.origin    = chunk[i].origin;
      ray.direction = chunk[i].direction;
      ray.tMin      = 0.;
      ray.tMax      = std::numeric_limits<double>::infinity();
      goldDistances[begin+i] = chunk[i].hitDistance;
    }
  }
  std::cout << "loaded " << prettyNumber(numRays) << " rays (single ray front)" << std::endl;
  return ret;
}

/*! compares the traced hits against the gold hit distances; a gold
    distance that is not finite or is negative means 'no hit
    expected'. Returns true if all hits match within the given
    relative tolerance */
bool checkHits(const std::vector<DPRTHit> &hits,
               const std::vector<double>  &goldDistances,
               double relTolerance)
{
  size_t numOK = 0, numMissedHits = 0, numExtraHits = 0, numWrongDist = 0;
  double maxRelErr = 0.;
  size_t firstBad = size_t(-1);
  for (size_t i=0;i<hits.size();i++) {
    const double gold = goldDistances[i];
    const bool goldHit = std::isfinite(gold) && gold >= 0.;
    const bool ourHit  = hits[i].primID >= 0;
    bool ok = true;
    if (goldHit && !ourHit) {
      numMissedHits++; ok = false;
    } else if (!goldHit && ourHit) {
      numExtraHits++; ok = false;
    } else if (goldHit && ourHit) {
      double relErr = std::abs(hits[i].t-gold)/std::max(1.,std::abs(gold));
      maxRelErr = std::max(maxRelErr,relErr);
      if (!(relErr <= relTolerance)) { numWrongDist++; ok = false; }
    }
    if (ok) numOK++;
    else if (firstBad == size_t(-1)) firstBad = i;
  }
  const size_t numBad = hits.size()-numOK;
  std::cout << "checking " << prettyNumber(hits.size())
            << " hits against gold (rel tolerance " << relTolerance << "):" << std::endl;
  std::cout << "  ok                 : " << numOK << std::endl;
  std::cout << "  missed hits        : " << numMissedHits << std::endl;
  std::cout << "  extra hits         : " << numExtraHits << std::endl;
  std::cout << "  distance mismatches: " << numWrongDist << std::endl;
  std::cout << "  max rel dist error : " << maxRelErr << std::endl;
  if (firstBad != size_t(-1))
    std::cout << "  first bad ray #" << firstBad
              << ": gold t=" << goldDistances[firstBad]
              << ", traced primID=" << hits[firstBad].primID
              << " t=" << hits[firstBad].t << std::endl;
  std::cout << "CHECK_MISMATCHES " << numBad << std::endl;
  std::cout << (numBad == 0 ? "CHECK PASSED" : "CHECK FAILED") << std::endl;
  return numBad == 0;
}

DPRTModel toDPRT(DPRTContext ctx,
                       mini::Scene::SP miniModel)
{
  assert(ctx);

  std::map<mini::Object::SP,DPRTGroup> dprtGroupFor;

  std::vector<DPRTGroup> instanceGroups;
  std::vector<mini::common::affine3d> instanceTransforms;
  uint64_t uniqueMeshIDs = 0;
  for (auto inst : miniModel->instances) {
    if (!dprtGroupFor[inst->object]) {
      std::vector<DPRTTriangles> meshes;
      for (auto miniMesh : inst->object->meshes) {
        DPRTTriangles dt
          = dprtCreateTriangles(ctx,
                                 uniqueMeshIDs++,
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



void trace(DPRTModel dpModel,
           std::vector<DPRTRay *> &devRayFronts,
           std::vector<DPRTHit *> &devHitFronts,
           std::vector<int>      &devRayCounts)
{
  for (int i=0;i<devRayFronts.size();i++) 
    dprtTrace(dpModel,devRayFronts[i],devHitFronts[i],devRayCounts[i]);
}

int main(int ac, char **av)
{
  std::string inModelName = "";
  std::string inRaysName = "";
  std::string inHitsName = "";
  std::string outHitsName = "";
  double numSecsForMeasure = 4.;
  double checkTolerance = 1e-9;

  for (int i=1;i<ac;i++) {
    const std::string arg = av[i];
    if (arg == "-oh")
      outHitsName = av[++i];
    else if (arg == "-imf")
      inModelName = av[++i];
    else if (arg == "-irf")
      inRaysName = av[++i];
    else if (arg == "--check-tolerance")
      checkTolerance = std::stod(av[++i]);
    else if (arg == "--watchDog")
      watchDog::timeToTrigger = std::stoi(av[++i]);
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

  std::vector<double> goldDistances;
  const bool haveGoldHits
    = endsWith(inRaysName,".raysAndHits") || endsWith(inRaysName,".dpRaysAndHits");
  std::vector<std::vector<DPRTRay>> hostRayFronts
    = haveGoldHits
    ? loadRaysAndHits(inRaysName,goldDistances)
    : loadRays(inRaysName);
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
  watchDog::end();

  if (haveGoldHits) {
    // a rays-and-hits file always yields exactly one ray front
    std::vector<DPRTHit> hits(devRayCounts[0]);
    cudaMemcpy(hits.data(),devHitFronts[0],hits.size()*sizeof(DPRTHit),
               cudaMemcpyDefault);
    if (!checkHits(hits,goldDistances,checkTolerance))
      return 1;
  }
  return 0;
}

