function VaRandES = load_copula_models(K, reestFreq, pfWeights)
%LOAD_COPULA_MODELS Load Copula models.
%
%   VaRandES = LOAD_COPULA_MODELS(K, reestFreq, pfWeights) loads pre-
%   computed VaR, ES and empirical PITs from copula models.
%
%   INPUT:
%       K:          Number of assets
%       reestFreq:  Re-estimation frequency (Only for baseline models)
%       pfWeights:  String, portfolio weights. Options:
%                   'equal' - equally weighted portfolio
%                   'GMV'   - global minimum variance portfolio

switch pfWeights
    case 'equal'
        switch reestFreq
            case 21
                path = sprintf(['Output/VaRandES/Equal Weights/Tw21/' ...
                                'VaRandES_EquallyWeighted_K_%d.mat'], K);
            case 250
                path = sprintf(['Output/VaRandES/Equal Weights/Tw250/' ...
                                'VaRandES_EquallyWeighted_K_%d.mat'], K);
        end

    case 'GMV'
        path = sprintf('Output/VaRandES/GMV Weights/VaRandES_MVPortfolio_K_%d.mat', K);

    otherwise
        error(['load_copula_models: unknown portfolio weights' ...
               ' ''%s''. Expected ''equal'' or ''GMV''.'], pfWeights);
end

VaRandES = load(path);
VaRandES = VaRandES.VaRandES;

% Prepare result structure to be merged with other models
VaRandES.VaR = squeeze(VaRandES.VaR);
VaRandES.ES  = squeeze(VaRandES.ES);

end