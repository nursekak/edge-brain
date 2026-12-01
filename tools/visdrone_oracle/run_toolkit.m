function run_toolkit(toolkitDir, datasetPath, resPath, outCsv)
% Run the official VisDrone2018-DET toolkit and write its metrics unrounded.
%
% Calls the toolkit's own saveAnnoRes and calcAccuracy. evalDET.m is skipped:
% it hard-codes paths, displays images, and rounds with roundn.
%
%   toolkitDir   clone of github.com/VisDrone/VisDrone2018-DET-toolkit
%   datasetPath  folder with annotations/ and images/
%   resPath      folder with one detection txt per annotation file
%   outCsv       output: AP_all,AP_50,AP_75,AR_1,AR_10,AR_100,AR_500 in percent

addpath(fullfile(toolkitDir, 'utils'));
if ~exist('mean2')
  % mean2 ships with the MATLAB Image Processing Toolbox, not Octave core.
  addpath(fullfile(fileparts(mfilename('fullpath')), 'shims'));
end

gtPath = fullfile(datasetPath, 'annotations');
imgPath = fullfile(datasetPath, 'images');
nameImgs = findImageList(gtPath);
numImgs = length(nameImgs);

[allgt, alldet] = saveAnnoRes(gtPath, resPath, imgPath, numImgs, nameImgs);
[AP_all, AP_50, AP_75, AR_1, AR_10, AR_100, AR_500] = calcAccuracy(numImgs, allgt, alldet);

fid = fopen(outCsv, 'w');
fprintf(fid, 'AP_all,AP_50,AP_75,AR_1,AR_10,AR_100,AR_500\n');
fprintf(fid, '%.15g,%.15g,%.15g,%.15g,%.15g,%.15g,%.15g\n', ...
        AP_all, AP_50, AP_75, AR_1, AR_10, AR_100, AR_500);
fclose(fid);
end
