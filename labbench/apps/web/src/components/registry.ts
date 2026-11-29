import { lazy, type ComponentType } from "react";
import { CodeCell } from "./CodeCell";
import { Diagram } from "./Diagram";
import { Callout, Quiz, BreakIt, Innovate, Predict, ThreeWays } from "./Blocks";

type Loader = () => Promise<Record<string, unknown>>;
const L = (imp: Loader, name: string) => lazy(() => imp().then((m) => ({ default: m[name] as ComponentType<any> })));

const gen = () => import("./labs/Generic");
const ml1 = () => import("./labs/ML1");
const ml2 = () => import("./labs/ML2");
const dl1 = () => import("./labs/DL1");
const dl2 = () => import("./labs/DL2");
const dl3 = () => import("./labs/DL3");
const fnd = () => import("./labs/Found");
const app = () => import("./labs/Apps");
const iot1 = () => import("./labs/IoT1");
const iot2 = () => import("./labs/IoT2");
const dc = () => import("./labs/DecisionCenterLab");
const pl2 = () => import("./labs/Play2");
const pl3 = () => import("./labs/Play3");
const pl4 = () => import("./labs/Play4");
const pl5 = () => import("./labs/Play5");
const pl6 = () => import("./labs/Play6");
const pl7 = () => import("./labs/Play7");
const pl8 = () => import("./labs/Play8");
const pl9 = () => import("./labs/Play9");
const pl10 = () => import("./labs/Play10");
const pl11 = () => import("./labs/Play11");
const pl12 = () => import("./labs/Play12");
const pl13 = () => import("./labs/Play13");
const pl14 = () => import("./labs/Play14");
const pl15 = () => import("./labs/Play15");
const pl16 = () => import("./labs/Play16");
const lr = () => import("./LinearRegressionLab");

const groups: [Loader, string[]][] = [
  [gen, ["FormulaLab", "FunctionPlotLab", "ChecklistLab", "CompareLab"]],
  [ml1, ["ClassifierLab", "DataLab", "ThresholdLab", "KFoldViz"]],
  [ml2, ["KMeansLab", "PCAViz", "BiasVarianceLab", "BoostingLab", "SVMLab", "AnomalyLab", "TimeSeriesLab", "TuningLab", "ImportanceLab", "TreeDepthLab"]],
  [dl1, ["NNPlayground", "BackpropViz", "PerceptronLab", "ArchitectureBuilderLab", "OptimizerRaceLab", "GradientDescentLab", "ConvViz", "RNNViz"]],
  [dl2, ["EmbeddingExplorer", "AttentionExplorer", "PosEncodingViz", "TokenizerLab", "SamplingLab", "LatentSpaceViz", "GANViz", "DiffusionViz", "GNNViz", "GridWorldLab", "BanditLab", "ContrastiveViz"]],
  [dl3, ["QuantizationLab", "PreferenceLab", "SaliencyLab", "AugmentationLab", "DistillationLab", "PruningLab", "FloatFormatLab", "DebugTrainingLab", "AblationLab", "FairnessLab"]],
  [fnd, ["VectorLab", "ProbabilityLab", "BroadcastViz", "StatsLab"]],
  [app, ["LocalChatLab", "PromptLab", "RAGLab", "AgentLab", "GuardrailLab", "WebcamClassifierLab", "SpectrogramLab", "ApiLab", "EvalLab"]],
  [iot1, ["BandGapViz", "CircuitLab", "LogicGateLab", "ADCLab", "PWMLab", "ResistorColorLab", "SensorLab", "SignalFilterLab", "MotorLab"]],
  [iot2, ["MicroSim", "DebounceViz", "BusViz", "RTOSViz", "MQTTSim", "SensorDashboardSim", "FlowSim", "TinyMLLab", "BOMLab"]],
  [dc, ["DecisionCenterLab"]],
  [pl2, ["InitDepthLab", "LossFitLab", "ScalingLab", "KVCacheLab", "LoRALab", "TransferLab", "SeedVarianceLab", "DeployParetoLab"]],
  [pl4, ["EarlyStopLab", "ParamCounterLab", "EmbeddingTrainLab", "LossSurfaceLab", "LearningCurveLab", "PromptLinterLab", "ToolSchemaLab", "PinLab", "ThreatModelLab"]],
  [pl5, ["ADCPWMLab", "AliasLab", "MqttTopicLab", "ChunkLab", "QuantWeightsLab", "CostThresholdLab"]],
  [pl6, ["BayesLab", "CLTLab", "GradFlowLab", "TimerMathLab", "SchedulabilityLab", "ProtocolOverheadLab"]],
  [pl7, ["ConfusionMetricsLab", "ExpSmoothLab", "NoiseScheduleLab", "ConvShapeLab", "LoadedDividerLab", "ThermistorLab"]],
  [pl8, ["LogOddsLab", "NaiveBayesLab", "ActivationGradLab", "DiscountLab", "RCTimeLab", "DownsampleLab"]],
  [pl9, ["PrecisionLab", "CurveDiagnoseLab", "IoUNmsLab", "ServoStepperLab", "BusTimeLab", "ContextBudgetLab"]],
  [pl10, ["MatrixTransformLab", "BroadcastLab", "RecallAtKLab", "FairnessThresholdLab", "BatchingLab", "DiodeLoadLine"]],
  [pl11, ["ForestVoteLab", "ShapWaterfallLab", "SpectrumLab", "SeriesParallelLab", "GiniSplitLab", "RandomSearchLab"]],
  [pl12, ["BoostRoundsLab", "ChooseKLab", "DistillTempLab", "AugmentSafetyLab", "InjectionFilterLab", "MemoryBudgetLab"]],
  [pl13, ["FeatureScaleLab", "ExplainedVarianceLab", "ComputeCostLab", "EvalSampleSizeLab", "MessagePassingLab", "LeakageLab", "RobustZLab"]],
  [pl14, ["InfoNCELab", "AblationTableLab", "PriceBreakLab", "GroupByLab", "FpsBudgetLab", "LRRangeLab"]],
  [pl15, ["KernelLiftLab", "ScaledDotLab", "BottleneckDenoiseLab", "ChainRuleLab", "GANMinimaxLab", "FlowRoutingLab", "RunCompareLab", "OcclusionLab", "PersistenceLab"]],
  [pl16, ["RuleVsLearnedLab", "GateLearnLab", "BPEMergeLab", "ModelPickerLab", "CitationCoverageLab", "ReplicationLab"]],
  [pl3, ["NetworkLab", "LinkBudgetLab", "PowerTimelineLab", "OTALab", "MultimeterLab", "PlacementLab", "DecouplingLab", "PlantSimLab", "EdgeCloudLab", "TraceLab", "EnvLab"]],
  [lr, ["LinearRegressionLab"]],
];

export const components: Record<string, unknown> = {
  CodeCell,
  Diagram,
  Callout,
  Quiz,
  BreakIt,
  Innovate,
  Predict,
  ThreeWays,
};
for (const [imp, names] of groups) for (const n of names) components[n] = L(imp, n);

export const INTERACTIVE_NAMES = groups.flatMap((g) => g[1]).concat(["CodeCell"]);
